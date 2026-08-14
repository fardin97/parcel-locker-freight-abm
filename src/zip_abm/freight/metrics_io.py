# src/zip_abm/freight/metrics_io.py
from __future__ import annotations
from pathlib import Path
import csv

def write_metrics_csv(metrics, out_csv: str | Path):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # dump dataclass __dict__ style
    d = metrics.__dict__.copy()

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in d.items():
            w.writerow([k, v])

def write_orders_csv(orders: dict, out_csv: str | Path):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # pick a stable set of fields
    fields = [
        "oid", "pid", "dc_id", "n_pkg",
        "delivery_to_locker", "locker_id", "attended",
        "attempts", "created_t", "delivered_ok", "delivered_t", "picked_up_t",
        "t_dispatch_to_delivered_s", "t_loaded_to_delivered_s",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for o in orders.values():
            row = [getattr(o, c, None) for c in fields]
            w.writerow(row)
