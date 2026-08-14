# Study design

## Research question

The experiment asks how parcel-locker adoption, sequential network expansion,
and delivery-vehicle capacity change both last-mile emissions and the
distribution of modeled local NOx burden among demographic groups. The design
keeps carrier routes and customer pickup travel inside the same system boundary.

## Study contexts

Three contrasting ZCTAs were modeled in each city. The labels describe the role
of each case in this study; they are not universal classifications of the ZIP
codes or representative citywide samples.

| City | Context | ZCTA |
|---|---|---:|
| New York City | Residential | 11221 |
| New York City | Mixed-use | 11218 |
| New York City | High-activity | 10001 |
| Seattle | Residential | 98115 |
| Seattle | Mixed-use | 98122 |
| Seattle | High-activity | 98104 |

## Synthetic population and demand

Each city's residential reference context uses 35,000 synthetic person agents.
The other contexts are scaled in proportion to the relevant Census/ACS
population measure. This is a spatially allocated synthetic sample, not a claim
that every real resident was simulated.

Agents are assigned to Census blocks and residential locations, then receive
demographic, household, vehicle-availability, employment, commute-mode, and
destination attributes. For each modeled person, an ordinal-logit formulation
uses age, gender, household size, household vehicles, and income indicators to
generate an online-order frequency category. A daily Bernoulli draw determines
whether that person places an order in a simulation day.

The operational model connects five interacting entity classes:

1. person agents generating demand and, when applicable, locker-pickup travel;
2. orders assigned to home delivery or the nearest active locker;
3. distribution centers clustering and dispatching demand;
4. delivery drivers routing, parking, walking subclusters, attempting service,
   redelivering, and idling; and
5. parcel lockers serving both drivers and recipients through queues.

Drive and walk networks come from OpenStreetMap. Census/TIGER, ACS, LODES, and
public building or address-point sources support geography, demographics,
commuting, and residential placement. Source families and redistribution
boundaries are documented in [`../DATA_SOURCES.md`](../DATA_SOURCES.md).

## Balanced full-factorial experiment

| Factor | Levels | Interpretation |
|---|---|---|
| Parcel-locker preference | 5.5%, 25%, 50%, 75%, 100% | Share of orders assigned to lockers |
| Active lockers | 2, 3, 4 | Nested site sequence: sites 1–2, then site 3, then site 4 |
| Capacity–fleet configuration | 200, 300, 400 packages | Vehicle capacity with the driver pool scaled inversely |
| Stochastic replication | 10 matched seeds | Same seed set in every design cell |
| Horizon | 1 modeled day per seed | Monte Carlo replication, not observed longitudinal data |

The ten seeds are `1`, `5`, `10`, `100`, `176092387`, `233227757`,
`829139639`, `877132087`, `1206282609`, and `1244265337`.

The design contains 45 policy cells per context:

```text
5 preference levels × 3 locker counts × 3 capacity–fleet levels = 45 cells
45 cells × 10 seeds × 6 contexts = 2,700 simulations
```

Each city contributed 1,350 completed simulations and 21,600 aggregate
context–group records. The public QC table confirms all 135 scenario cells per
city were complete and that share, imbalance, and NOx mass-balance residuals
were at floating-point tolerance.

## Outcomes and inference

The analysis reports two complementary outcome families:

- system outputs such as vehicle miles and CO2, NOx, and PM10 mass; and
- demographic burden-share imbalance, defined as a group's share of allocable
  modeled local burden minus its share of the context population.

The demographic analysis covers 16 mutually exhaustive groups across race,
Hispanic ethnicity, age, and income. Because each domain is compositional, a
positive change for one group is balanced by a negative change elsewhere. A
percentage-point shift is therefore a redistribution measure, not an
independent count of residents harmed or helped.

The same random seed appears in every policy cell, so seed is treated as a
repeated-measures subject:

- design-wide tests use an orthogonal within-seed factorial decomposition;
- Greenhouse–Geisser correction adjusts degrees of freedom when the covariance
  of repeated contrasts is nonspherical;
- low-to-high endpoint directions use an exact paired sign-flip test over all
  `2^10 = 1,024` assignments; and
- Benjamini–Hochberg adjustment controls FDR across the 48 context–group tests
  within each city and effect.

The reusable implementation is in
[`../src/zip_abm/analysis/factorial_inference.py`](../src/zip_abm/analysis/factorial_inference.py).

## Reproducibility and interpretation boundary

- The public repository contains reusable model code, aggregate results, and
  statistical methods, but not a one-command recreation of the dissertation.
- The AERMOD integration used by the private research workflow is omitted
  because it depends on proprietary inputs that cannot be redistributed. No
  concentration surfaces are included. See
  [`EMISSIONS_PROVENANCE.md`](EMISSIONS_PROVENANCE.md).
- Ten seeds quantify simulation noise for one modeled day. They do not capture
  day-to-day demand, meteorological, behavioral, emissions-factor, ACS, or
  model-structural uncertainty.
- Results are scenario-based associations within six case studies. They are not
  measured exposure, inhaled dose, health risk, causal effects, or citywide
  population estimates.
