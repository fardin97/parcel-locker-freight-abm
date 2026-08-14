# src/zip_abm/io/demographics.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests


def _census_get(url: str, params: Dict[str, str], timeout: int = 120):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if not data or len(data) < 2:
        raise RuntimeError(f"Unexpected Census API response: {data}")
    cols = data[0]
    rows = data[1:]
    return pd.DataFrame(rows, columns=cols)


# -----------------------------
# 2020 Decennial PL 94-171
# -----------------------------
PL2020_URL = "https://api.census.gov/data/2020/dec/pl"


def fetch_pl2020_race_hisp_blocks(
    blocks_gdf,
    cache_dir: Path,
    api_key: str | None = None,
    logger=None,
):
    """
    Fetch block-level race and hispanic counts from 2020 Decennial PL (P1 and P2).
    Works by querying per-tract to keep responses small.

    Returns a DataFrame with GEOID20 and:
      race_total, race_white, race_black, race_aian, race_asian, race_nhpi, race_sor, race_two_plus,
      hisp_total, hisp, nonhisp
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    blocks = blocks_gdf.copy()
    geoid = blocks["GEOID20"].astype(str).values
    state = geoid[0][:2]

    # tract/county from GEOID20
    county = np.array([g[2:5] for g in geoid], dtype=object)
    tract = np.array([g[5:11] for g in geoid], dtype=object)

    # variables (common codes for 2020 PL)
    vars_race = {
        "race_total": "P1_001N",
        "race_white": "P1_003N",
        "race_black": "P1_004N",
        "race_aian": "P1_005N",
        "race_asian": "P1_006N",
        "race_nhpi": "P1_007N",
        "race_sor": "P1_008N",
        "race_two_plus": "P1_009N",
    }
    vars_hisp = {
        "hisp_total": "P2_001N",
        "hisp": "P2_002N",
        "nonhisp": "P2_003N",
    }

    get_vars = list(vars_race.values()) + list(vars_hisp.values())
    get_str = ",".join(get_vars)

    out_rows = []

    # query per county+tract
    uniq = pd.DataFrame({"county": county, "tract": tract}).drop_duplicates()
    for c, t in uniq.itertuples(index=False, name=None):
        cache_path = cache_dir / f"pl2020_race_hisp_state{state}_county{c}_tract{t}.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path, dtype=str)
        else:
            params = {
                "get": get_str,
                "for": "block:*",
                "in": f"state:{state}+county:{c}+tract:{t}",
            }
            if api_key:
                params["key"] = api_key
            if logger:
                logger.info("Census PL2020 API: county=%s tract=%s", c, t)
            df = _census_get(PL2020_URL, params=params)
            df.to_csv(cache_path, index=False)

        # build GEOID20 and keep only our blocks
        # PL returns state, county, tract, block
        df["GEOID20"] = df["state"] + df["county"] + df["tract"] + df["block"]
        keep = df["GEOID20"].isin(set(geoid))
        df = df.loc[keep].copy()

        # rename vars
        ren = {v: k for k, v in {**vars_race, **vars_hisp}.items()}
        df = df.rename(columns=ren)
        out_rows.append(df[["GEOID20"] + list(ren.values())])

    if not out_rows:
        raise RuntimeError("No PL2020 data returned.")

    out = pd.concat(out_rows, ignore_index=True)
    # numeric
    for c in [*vars_race.keys(), *vars_hisp.keys()]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    return out


# -----------------------------
# ACS 5-year: age at block group
# -----------------------------
def fetch_acs5_age_blockgroups(
    blocks_gdf,
    acs_year: int,
    cache_dir: Path,
    api_key: str | None = None,
    logger=None,
):
    """
    Fetch ACS5 B01001 (sex by age) at block-group level, then compute age bins:
      u18, a18_35, a35_65, a65p

    Returns:
      DataFrame with GEOID_BG (12-digit) and age_u18, age_18_35, age_35_65, age_65p
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    geoid = blocks_gdf["GEOID20"].astype(str).values
    state = geoid[0][:2]
    county = np.array([g[2:5] for g in geoid], dtype=object)
    tract = np.array([g[5:11] for g in geoid], dtype=object)

    url = f"https://api.census.gov/data/{int(acs_year)}/acs/acs5"

    # B01001 variable codes (E = estimate)
    def v(n): return f"B01001_{int(n):03d}E"

    # totals
    total = v(1)

    # male: 3-25 are age bins; female: 27-49
    # under 18:
    u18 = [v(3), v(4), v(5), v(6), v(27), v(28), v(29), v(30)]
    # 18-34 (exact):
    a18_34 = [v(7), v(8), v(9), v(10), v(11), v(12),
              v(31), v(32), v(33), v(34), v(35), v(36)]
    # 35-39 (we will split: 1/5 to include age 35, 4/5 to older)
    a35_39 = [v(13), v(37)]
    # 40-44,45-49,50-54,55-59,60-61,62-64:
    a40_64 = [v(14), v(15), v(16), v(17),
              v(38), v(39), v(40), v(41)]
    # 65-66 (split 1/2 to include 65, 1/2 to 65+):
    a65_66 = [v(20), v(44)]
    # 67+:
    a67p = [v(21), v(22), v(23), v(24), v(25),
            v(45), v(46), v(47), v(48), v(49)]

    get_vars = [total] + u18 + a18_34 + a35_39 + a40_64 + a65_66 + a67p
    get_str = ",".join(get_vars)

    out_rows = []
    uniq = pd.DataFrame({"county": county, "tract": tract}).drop_duplicates()
    for c, t in uniq.itertuples(index=False, name=None):
        cache_path = cache_dir / f"acs{acs_year}_b01001_state{state}_county{c}_tract{t}.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path, dtype=str)
        else:
            params = {
                "get": get_str,
                "for": "block group:*",
                "in": f"state:{state}+county:{c}+tract:{t}",
            }
            if api_key:
                params["key"] = api_key
            if logger:
                logger.info("Census ACS%s API: county=%s tract=%s", str(acs_year), c, t)
            df = _census_get(url, params=params)
            df.to_csv(cache_path, index=False)

        # build block group GEOID
        df["GEOID_BG"] = df["state"] + df["county"] + df["tract"] + df["block group"]

        # numeric
        for col in get_vars:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # compute bins
        u18_sum = df[u18].sum(axis=1)
        a18_34_sum = df[a18_34].sum(axis=1)
        a35_39_sum = df[a35_39].sum(axis=1)
        a40_64_sum = df[a40_64].sum(axis=1)
        a65_66_sum = df[a65_66].sum(axis=1)
        a67p_sum = df[a67p].sum(axis=1)

        df["age_u18"] = u18_sum
        df["age_18_35"] = a18_34_sum + 0.2 * a35_39_sum
        df["age_35_65"] = 0.8 * a35_39_sum + a40_64_sum + 0.5 * a65_66_sum
        df["age_65p"] = 0.5 * a65_66_sum + a67p_sum

        out_rows.append(df[["GEOID_BG", "age_u18", "age_18_35", "age_35_65", "age_65p"]])

    out = pd.concat(out_rows, ignore_index=True).drop_duplicates(subset=["GEOID_BG"])
    return out


def build_block_demographics(
    cfg,
    blocks_gdf,
    acs_year: int = 2022,
    api_key: str | None = None,
    logger=None,
):
    """
    Build a per-block demographics table with:
      - race categories (Decennial PL)
      - hispanic vs non-hispanic (Decennial PL)
      - age bins (ACS block group allocated down to blocks by POP20 share)

    Returns: DataFrame keyed by GEOID20.
    """
    # 1) race + hisp at block
    pl = fetch_pl2020_race_hisp_blocks(blocks_gdf, cache_dir=cfg.cache_dir, api_key=api_key, logger=logger)

    # 2) age at block group (ACS)
    bg = fetch_acs5_age_blockgroups(blocks_gdf, acs_year=acs_year, cache_dir=cfg.cache_dir, api_key=api_key, logger=logger)

    # allocate BG -> blocks
    b = blocks_gdf[["GEOID20", "POP20"]].copy()
    b["GEOID_BG"] = b["GEOID20"].astype(str).str.slice(0, 12)
    b["POP20"] = pd.to_numeric(b["POP20"], errors="coerce").fillna(0.0)

    bg = bg.copy()
    bg["GEOID_BG"] = bg["GEOID_BG"].astype(str)

    # weights within our block subset
    bg_pop = b.groupby("GEOID_BG", as_index=False)["POP20"].sum().rename(columns={"POP20": "POP_BG_in_zip"})
    b = b.merge(bg_pop, on="GEOID_BG", how="left")
    b["w"] = np.where(b["POP_BG_in_zip"] > 0, b["POP20"] / b["POP_BG_in_zip"], 0.0)

    b = b.merge(bg, on="GEOID_BG", how="left")
    for col in ("age_u18", "age_18_35", "age_35_65", "age_65p"):
        b[col] = pd.to_numeric(b[col], errors="coerce").fillna(0.0) * b["w"]

    # merge everything
    out = b.merge(pl, on="GEOID20", how="left")

    # fill NA
    for c in out.columns:
        if c == "GEOID20":
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    return out
