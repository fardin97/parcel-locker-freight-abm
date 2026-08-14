import numpy as np
import pandas as pd


def synthesize_attributes(cfg, agents_df, logger=None):
    """
    Adds person/household attributes (scaffold):
      - gender_male (0/1)
      - age (18-65)
      - hh_size (1-6)
      - hh_cars (0-3)
      - income_group (categorical bins aligned to your equation dummies)
      - emp_bin: 0 full-time, 1 part-time/student, 2 no-travel (unemp/retired)
      - mode_bin: 0 car, 1 transit, 2 walk, 3 bike, 4 wfh, 5 taxi, 6 van (van used later for DD)

    NOTE: This is intentionally simple; later we’ll plug in ACS marginals.
    """
    rng = np.random.default_rng(cfg.seed + 999)
    n = len(agents_df)
    out = agents_df.copy()

    # gender
    out["gender_male"] = rng.binomial(1, 0.49, size=n).astype(np.int8)

    # age: skew a bit toward working ages
    # mixture: uniform + normal
    a1 = rng.integers(18, 66, size=n)
    a2 = np.clip(rng.normal(36, 12, size=n).round().astype(int), 18, 65)
    mix = rng.binomial(1, 0.6, size=n)
    out["age"] = np.where(mix == 1, a2, a1).astype(np.int16)

    # household size (more 1-3)
    hh_probs = np.array([0.34, 0.28, 0.18, 0.10, 0.06, 0.04])  # sizes 1..6
    out["hh_size"] = (rng.choice(np.arange(1, 7), size=n, p=hh_probs)).astype(np.int8)

    # hh cars correlated with hh size (NYC tends low)
    base = rng.choice([0, 1, 2, 3], size=n, p=[0.65, 0.25, 0.08, 0.02])
    bump = (out["hh_size"].to_numpy() >= 4).astype(int) * rng.binomial(1, 0.35, size=n)
    out["hh_cars"] = np.clip(base + bump, 0, 3).astype(np.int8)

    # employment: full-time vs part-time/student vs no-travel
    # slightly depends on age
    age = out["age"].to_numpy()
    p_notravel = np.where(age >= 62, 0.35, 0.12)
    is_notravel = rng.binomial(1, p_notravel, size=n).astype(bool)
    emp = np.zeros(n, dtype=np.int8)
    emp[is_notravel] = 2
    remain = ~is_notravel
    emp[remain] = rng.choice([0, 1], size=remain.sum(), p=[0.72, 0.28]).astype(np.int8)
    out["emp_bin"] = emp

    # income group aligned to your equation:
    # base: <25k, then 25-50, 50-75, 75-100, 100+
    # make it loosely related to employment + age
    inc = np.empty(n, dtype=np.int8)
    for i in range(n):
        if out.loc[i, "emp_bin"] == 2:
            inc[i] = rng.choice([0, 1, 2, 3, 4], p=[0.50, 0.25, 0.15, 0.07, 0.03])
        else:
            if out.loc[i, "age"] < 25:
                inc[i] = rng.choice([0, 1, 2, 3, 4], p=[0.35, 0.30, 0.20, 0.10, 0.05])
            else:
                inc[i] = rng.choice([0, 1, 2, 3, 4], p=[0.22, 0.30, 0.25, 0.13, 0.10])
    out["income_group"] = inc  # 0..4
    out["income_bin"] = out["income_group"].astype(np.int8)

    # commute mode: only if traveling (emp != 2)
    mode = np.full(n, 4, dtype=np.int8)  # wfh default for no-travel
    trav = (out["emp_bin"].to_numpy() != 2)

    # if has car: some use car/taxi; otherwise transit/walk/bike
    has_car = (out["hh_cars"].to_numpy() > 0)
    for i in np.where(trav)[0]:
        if has_car[i]:
            mode[i] = rng.choice([0, 1, 2, 3, 5], p=[0.55, 0.30, 0.08, 0.03, 0.04])
        else:
            mode[i] = rng.choice([1, 2, 3], p=[0.78, 0.18, 0.04])
    out["mode_bin"] = mode

    if logger:
        logger.info("Synthpop scaffold done: emp bins=%s", out["emp_bin"].value_counts().to_dict())

    return out
