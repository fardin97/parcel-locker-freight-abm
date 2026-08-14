# Parcel-locker freight agent-based model

A geospatial Python model for studying how parcel-locker adoption and last-mile
delivery operations interact with demand, routing, failed deliveries, personal
pickup travel, vehicle activity, emissions, and aggregate exposure.

This repository is a publication-focused extraction of the model's reusable
source package. Multi-gigabyte raw geospatial inputs, caches, generated runs,
and research workspaces are deliberately excluded.

## System design

```mermaid
flowchart LR
    A["Public geospatial and demographic inputs"] --> B["Synthetic people and households"]
    C["OSM drive and walk networks"] --> D["Cached network routers"]
    B --> E["Parcel demand and delivery choice"]
    E --> F["Distribution-center dispatch"]
    F --> G["Driver routes, parking, dolly tours, delivery attempts"]
    G --> H["Home deliveries and parcel lockers"]
    H --> I["Personal locker-pickup trips"]
    D --> G
    D --> I
    G --> J["VMT, service, time, and emissions metrics"]
    I --> J
    J --> K["Spatial exposure and equity summaries"]
```

The main package is organized around seven concerns:

- `io`: Census/TIGER, LODES, building, and demographic acquisition helpers;
- `synthpop`: rule-based synthetic-population construction;
- `network`: OSM graph preparation and cached routing;
- `spatial`: blocks, building assignment, and spatial utilities;
- `freight`: demand, dispatch, clustering, driver operations, parcel lockers,
  emissions, trips, VMT, and daily/multi-run simulation;
- `sim`: person commute movement; and
- `exposure`: aggregate network and population exposure summaries.

## Research questions supported

- How does parcel-locker preference redistribute home-delivery and pickup VMT?
- How do van capacity, distribution-center dispatch, and cluster radius affect
  failed deliveries and driver time?
- How do speed-dependent moving and idling factors change CO2, NOx, and PM10
  estimates?
- Which neighborhoods or population groups receive different aggregate
  exposure burdens under alternative facility and delivery scenarios?

The code supports those analyses; this publication copy does not claim that
every research scenario has been independently reproduced from a fresh data
download.

## Install

Python 3.11 is recommended. Geospatial packages may be easiest to install with
conda/mamba, but a standard virtual environment also works when compatible
binary wheels are available.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
```

The package imports as `zip_abm` for backward compatibility with the research
codebase:

```python
from zip_abm.config import Config

cfg = Config(zcta="11221", seed=42, n_agents=2_000)
```

`Config` creates local `outputs/cache` and `outputs/logs` directories. Network
downloads and a real run require internet access, source-data review, and
scenario locations for distribution centers and lockers. Read
[`DATA_SOURCES.md`](DATA_SOURCES.md) before attempting a full experiment.

## Core assumptions visible in the default configuration

| Area | Default or formulation |
|---|---|
| Study area | ZCTA 11221 |
| Reproducibility seed | 42 |
| Publication-scale population | 2,000 agents |
| Driver work window | 07:30-08:30 departure; 19:00 end/cutoff |
| Drivers | 11 per distribution center |
| Van capacity | 200 parcels |
| Delivery attempts | Up to 4 |
| Parcel-locker preference | 0.055 |
| Subcluster radius | 0.25 mile |
| Moving emissions | Piecewise-linear interpolation at 5, 20, 25, and 35 mph |
| Pollutants | CO2, NOx, PM10 |

These are model inputs, not universal empirical constants. Scenario-specific
facility coordinates are intentionally blank in `Config` and must be supplied
by the researcher.

## Verification

The public test suite checks deterministic mathematical and packaging
invariants without downloading data: ordinal probabilities sum to one,
weighted clustering handles basic edge cases, moving/idling emissions retain
their units, configuration paths remain local, modules compile, and the release
contains no private paths or large/raw artifacts.

```bash
python -m unittest discover -s tests -v
```

See [`QUALITY_REPORT.md`](QUALITY_REPORT.md) for the checked boundary.

## Limitations

- The current configuration includes calibrated or literature-derived values
  whose complete source-by-parameter data dictionary still needs publication.
- Facility coordinates and some scenario-specific inputs are not bundled.
- OSM and public-data services change; reproducible studies should archive
  source versions and checksums separately where their terms allow.
- Synthetic demand and routing outputs are model results, not observed trips.
- Emissions are factor-based estimates and do not replace regulatory inventory
  or dispersion modeling.
- Aggregate exposure summaries should not be interpreted as individual health
  effects or causal estimates.

## Author and reuse

Mustafa Fardin, Pennsylvania State University. Citation metadata are in
[`CITATION.cff`](CITATION.cff).

No open-source license is granted in this publication copy. The model is part
of ongoing research and includes methods and parameters whose redistribution
and attribution should be reviewed before an open-source license is selected.
