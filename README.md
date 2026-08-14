# Multi-city parcel-locker freight ABM and exposure-equity analysis

A geospatial agent-based research system for testing how parcel-locker adoption
and network design reshape carrier operations, customer pickup travel,
pollutant emissions, and the demographic distribution of modeled local NOx
burden.

The study combines Census-block synthetic populations, e-commerce demand,
OpenStreetMap routing, delivery operations, MOVES4-derived emission factors, a
private AERMOD integration, and repeated-measures factorial inference across six
New York City and Seattle contexts. This repository publishes the reusable ABM,
statistical methods, and curated aggregate evidence. The private AERMOD code,
proprietary inputs, raw trajectories, and concentration surfaces are not
distributed and cannot be reproduced from this extraction alone.

## Research result at a glance

| Finding | Result |
|---|---:|
| Balanced experiment | 2,700 simulations |
| Full-preference system NOx change across six contexts | −79.0% to −84.6% |
| Median imbalance variation explained by preference | 52.8% NYC / 71.2% Seattle |
| Median variation explained by preference × locker siting | 20.0% NYC / 10.9% Seattle |
| Matched cross-city direction agreement for preference | 50.0% |

![Factorial importance and full-preference NOx results](figures/factorial_results.png)

The central result is not simply that greater locker adoption reduced simulated
NOx. Adoption was the dominant driver of demographic burden redistribution, and
locker siting was its strongest moderator. Preference effects were widespread
in both cities, yet matched demographic directions agreed only half the time.
The transferable conclusion is therefore that adoption and siting must be
evaluated together—not that the same population group will experience the same
direction in another city.

## Integrated model

```mermaid
flowchart LR
    A["Census, ACS, LODES, buildings"] --> B["Census-block synthetic residents"]
    C["OSM drive and walk networks"] --> D["Time-dependent routing"]
    B --> E["Ordinal-logit e-commerce demand"]
    E --> F["Home or parcel-locker assignment"]
    F --> G["DC clustering and driver dispatch"]
    D --> G
    G --> H["Routes, parking, walking tours, failures, idling"]
    H --> I["Carrier and customer VMT"]
    I --> J["MOVES4-derived CO2, NOx, PM10 factors"]
    J --> K["Private AERMOD integration"]
    K --> L["Block receptors and demographic allocation"]
    L --> M["Repeated-measures factorial inference"]
```

The ABM retains the interaction that makes lockers environmentally ambiguous:
carrier consolidation occurs while some recipients add pickup travel. It models
person demand, distribution-center dispatch, delivery-driver tours, parking and
walking subclusters, attended-delivery failures, redelivery, locker queues,
customer pickup mode, VMT, and moving/idling emissions.

## Study design

The experiment crosses:

- parcel-locker preference: 5.5%, 25%, 50%, 75%, and 100%;
- active lockers: 2, 3, and 4 in a nested deployment sequence;
- capacity–fleet configurations: 200, 300, and 400 packages; and
- ten common-random-number seeds for one modeled day in each context.

Three contrasting ZCTAs are modeled per city:

| City | Residential | Mixed-use | High-activity |
|---|---:|---:|---:|
| New York City | 11221 | 11218 | 10001 |
| Seattle | 98115 | 98122 | 98104 |

Each city's residential reference population contains 35,000 synthetic person
agents; other contexts are population-scaled. These are spatially allocated
synthetic samples, not complete enumerations of real residents.

See [`docs/STUDY_DESIGN.md`](docs/STUDY_DESIGN.md) for population construction,
the exact seeds, the `5 × 3 × 3 × 10 × 6` run calculation, outcome definitions,
and the inferential design.

## Statistical evidence

Seed is treated as a repeated-measures subject because the same ten seeds appear
in every policy cell. Design-wide effects use an orthogonal factorial
decomposition with Greenhouse–Geisser correction. Low-to-high policy contrasts
use exact paired sign flipping over all 1,024 assignments, followed by
Benjamini–Hochberg FDR control across 48 context–group outcomes per city and
effect.

The reusable implementation is in
[`src/zip_abm/analysis/factorial_inference.py`](src/zip_abm/analysis/factorial_inference.py).
Its Greenhouse–Geisser calculations were checked against the archived
seed-level analysis before release.

Curated aggregate evidence:

- [`results/factorial_effect_summary.csv`](results/factorial_effect_summary.csv)
  reports factor importance and supported outcome counts;
- [`results/main_factor_tradeoffs.csv`](results/main_factor_tradeoffs.csv)
  reports NOx and marginal-disparity endpoint contrasts;
- [`results/cross_city_transferability.csv`](results/cross_city_transferability.csv)
  tests whether matched effects transfer between cities; and
- [`results/simulation_qc.csv`](results/simulation_qc.csv) confirms full-grid
  completion and numerical mass/share balance.

The files contain no people, addresses, orders, routes, facilities, or
concentration surfaces. [`results/SOURCE_MANIFEST.csv`](results/SOURCE_MANIFEST.csv)
records the logical archive source, original checksum, and transformation for
each public table.

## Repository map

| Path | Contents |
|---|---|
| `src/zip_abm/io` | Census/TIGER, LODES, building, and demographic helpers |
| `src/zip_abm/synthpop` | Synthetic-population attributes |
| `src/zip_abm/network` | OSM graph preparation and cached routing |
| `src/zip_abm/freight` | Demand, dispatch, drivers, lockers, pickup travel, VMT, and emissions |
| `src/zip_abm/exposure` | Public spatial-allocation interface demo |
| `src/zip_abm/analysis` | Exact and repeated-measures factorial inference |
| `docs` | Study design and emissions/dispersion provenance |
| `results` | Aggregate-only findings, QC, and source manifest |
| `figures` | Recruiter- and publication-ready aggregate visualization |
| `tests` | Mathematical, packaging, privacy, and artifact invariants |

## Install and verify

Python 3.11 is recommended. Geospatial binary dependencies may be easiest to
install with conda/mamba; a standard virtual environment also works when
compatible wheels are available.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

A real operational run additionally requires reviewed public-data versions and
scenario locations for distribution centers and lockers. Read
[`DATA_SOURCES.md`](DATA_SOURCES.md) before attempting one.

## Emissions and AERMOD boundary

The public code applies MOVES4-derived speed-bin factors; it does not run MOVES4
or recreate its regulatory database. The research workflow's implemented
AERMOD integration remains private because it depends on proprietary inputs.
This repository does not distribute AERMOD, private meteorology or
configuration, source/receptor files, or concentration outputs, and it cannot
reproduce that stage independently.

The public repository does not substitute a simplified exposure result for the
private AERMOD stage. Full provenance, units, and the boundary of the public
spatial-allocation interface are documented in
[`docs/EMISSIONS_PROVENANCE.md`](docs/EMISSIONS_PROVENANCE.md).

## Limitations

- The six ZCTAs are contrasting case studies, not representative citywide
  samples.
- Ten seeds quantify Monte Carlo variation for one modeled day; they do not
  propagate meteorological, behavioral, demographic, factor-source, or
  structural uncertainty.
- Synthetic demand and routing are modeled behavior, not observed trips.
- Burden-share imbalance is compositional and conditional on allocable modeled
  NOx; it is not measured concentration, inhaled dose, health risk, or a causal
  estimate.
- Private inputs and large research artifacts prevent a one-command public
  recreation of the complete dissertation experiment.

## Author and reuse

Mustafa Fardin, Pennsylvania State University. Citation metadata are in
[`CITATION.cff`](CITATION.cff).

No open-source license is granted in this publication copy. Research ownership,
parameter-source attribution, proprietary-data obligations, and redistribution
rights should be reviewed before a license is selected.
