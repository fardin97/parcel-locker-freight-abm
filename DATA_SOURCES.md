# Data sources and publication boundary

The source package contains download and transformation helpers; it does not
bundle the large input/output tree used in the research workspace.

## Source families referenced by the code

| Source family | Typical role | Publication guidance |
|---|---|---|
| U.S. Census TIGER/Line | ZCTA and census-block geometries | Record vintage, URL, layer, CRS, and retrieval date for each run. |
| U.S. Census LODES | Workplace and commute distributions | Record release/year and comply with source documentation. |
| U.S. Census APIs | Aggregate demographic marginals | Save query definitions and variable dictionaries, not API responses with unnecessary fields. |
| OpenStreetMap | Drive/walk networks and routing attributes | Retain OSM attribution and record snapshot/download date. |
| Building or address-point sources | Candidate residences/facilities | Review local licensing and remove owner/address fields not needed by the model. |
| EPA MOVES4-derived factors | Speed-dependent moving and idling emissions | Record MOVES version, geography/year, source and fuel types, processes, environmental assumptions, export query, units, conversions, and checksum. The public code consumes derived factors; it does not run MOVES. |
| Private AERMOD inputs | Roadway dispersion and block-receptor estimates in the research workflow | Proprietary meteorology and related configurations are not redistributable. Do not publish the private runner, inputs, source/receptor files, or concentration surfaces. |

## Files intentionally excluded

- raw survey, parcel, building, and respondent-level tables;
- GeoPackages, shapefiles, rasters, GraphML caches, and downloaded archives;
- OSM query caches and routing caches;
- row-level synthetic populations, vehicle traces, and exposure surfaces;
- proprietary AERMOD inputs, private integration code, and concentration surfaces;
- fitted surrogate models and generated predictions;
- experiment logs, notebook checkpoints, videos, and plot batches; and
- duplicate workspace and ZIP copies.

The model should operate on the minimum necessary fields. In particular, owner
names and full street addresses are not required for an agent-based portfolio
demonstration and must not be added to this repository.

## Reproducible run record

A scientific run should record at least:

- code commit and environment lock;
- study area and coordinate reference system;
- every source URL, release/vintage, retrieval time, and checksum;
- preprocessing configuration and retained fields;
- random seed and agent count;
- facility locations and scenario parameters;
- simulation start/end time and replication count; and
- output units, aggregation level, and uncertainty summary.

The emissions and dispersion boundary is documented in
[`docs/EMISSIONS_PROVENANCE.md`](docs/EMISSIONS_PROVENANCE.md).

The current publication copy provides model source and lightweight invariants.
It does not include a complete archived data bundle or claim a one-command
replication of the dissertation experiments.
