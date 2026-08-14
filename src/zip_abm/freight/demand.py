# src/zip_abm/freight/demand.py
from __future__ import annotations
import numpy as np

# --- Category order (matches your equations 2-6) ---
CAT_FEW_YR   = 0  # "A few times a year"
CAT_1_MO     = 1  # "Once a month"
CAT_FEW_MO   = 2  # "A few times a month"
CAT_1_WK     = 3  # "Once a week"
CAT_SEV_WK   = 4  # "Several times a week or more"

CAT_NAMES = {
    CAT_FEW_YR: "few_times_year",
    CAT_1_MO: "once_month",
    CAT_FEW_MO: "few_times_month",
    CAT_1_WK: "once_week",
    CAT_SEV_WK: "several_week_or_more",
}

def _sigmoid(x: np.ndarray) -> np.ndarray:
    # stable sigmoid-ish for logit thresholds in your equations
    # but we follow your exact form 1/(1+exp(.))
    return 1.0 / (1.0 + np.exp(x))

def ordinal_probs(
    gender_male: np.ndarray,
    age: np.ndarray,
    inc_25_50: np.ndarray,
    inc_50_75: np.ndarray,
    inc_75_100: np.ndarray,
    hh_size: np.ndarray,
    hh_cars: np.ndarray,
) -> np.ndarray:
    """
    Returns probs shape (n, 5) in category order:
      [few_year, once_month, few_month, once_week, sev_week_or_more]
    Implements your equations (1)-(6) exactly.
    """
    # Zi from your equation (1)
    z = (
        -0.07238 * gender_male
        -0.02157 * age
        +0.34869 * inc_25_50
        +0.78928 * inc_50_75
        +1.33524 * inc_75_100
        +0.11920 * hh_size
        +0.21961 * hh_cars
    )

    # Equations (2)-(6)
    p_few_yr = _sigmoid(z + 0.7397)
    p_1_mo   = _sigmoid(z + 0.1050) - _sigmoid(z + 0.7397)
    p_few_mo = _sigmoid(z - 1.4817) - _sigmoid(z + 0.1050)
    p_1_wk   = _sigmoid(z - 2.1898) - _sigmoid(z - 1.4817)
    p_sev_wk = 1.0 - _sigmoid(z - 2.1898)

    P = np.vstack([p_few_yr, p_1_mo, p_few_mo, p_1_wk, p_sev_wk]).T
    # Clean numeric issues
    P = np.clip(P, 0.0, 1.0)
    row_sum = P.sum(axis=1, keepdims=True)
    # normalize if tiny drift
    row_sum = np.where(row_sum <= 0.0, 1.0, row_sum)
    P = P / row_sum
    return P

def sample_categories(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Vectorized categorical sampling. Returns cat codes (n,).
    """
    n = P.shape[0]
    u = rng.random(n)
    cdf = np.cumsum(P, axis=1)
    return (u[:, None] > cdf).sum(axis=1).astype(np.int8)

def category_to_monthly_frequency(cat: np.ndarray, cfg) -> np.ndarray:
    """
    Map category -> 'frequency per month' (float).
    You can tune these in cfg.

    Default values below are reasonable if you want to include "few times a year".
    If you want to match a population that orders >= once/month, set:
      cfg.exclude_few_times_year = True  (and we resample)
    """
    freq = np.empty_like(cat, dtype=np.float32)
    freq[:] = cfg.freq_month_few_times_year  # default
    freq[cat == CAT_1_MO]   = cfg.freq_month_once_month
    freq[cat == CAT_FEW_MO] = cfg.freq_month_few_times_month
    freq[cat == CAT_1_WK]   = cfg.freq_month_once_week
    freq[cat == CAT_SEV_WK] = cfg.freq_month_several_week_or_more
    return freq

def daily_order_probability(freq_month: np.ndarray) -> np.ndarray:
    return np.clip(freq_month / 30.0, 0.0, 1.0)

def bernoulli_orders(p_day: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(p_day.shape[0]) < p_day)

def estimate_availability_time_sec(emp_bin: np.ndarray, mode_bin: np.ndarray, rng: np.random.Generator, cfg) -> np.ndarray:
    """
    Availability schedule for attended deliveries.
    - Full-time -> after 5 PM +/- Normal(0,1) hours
    - Part-time/student -> after 2 PM +/- Normal(0,1) hours
    - Unemployed or WFH -> after 8 AM
    """
    avail = np.empty(emp_bin.shape[0], dtype=np.int32)

    # default: full-time 5 PM
    base_full = cfg.avail_full_time_sec
    base_part = cfg.avail_part_time_sec
    base_home = cfg.avail_home_sec

    # noise in seconds: Normal(0, 1 hour)
    noise = (rng.normal(0.0, cfg.avail_jitter_hours, size=emp_bin.shape[0]) * 3600.0).astype(np.int32)

    # emp_bin convention used earlier in your project:
    # 0 full-time, 1 part-time/student, 2 unemployed
    avail[:] = base_full
    avail[emp_bin == 1] = base_part
    avail[emp_bin == 2] = base_home

    # WFH also available all day after 8 AM
    avail[mode_bin == cfg.MODE_WFH] = base_home

    avail = avail + noise
    avail = np.clip(avail, cfg.start_sec, cfg.end_sec).astype(np.int32)
    return avail
