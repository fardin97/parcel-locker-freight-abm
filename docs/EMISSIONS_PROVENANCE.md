# Emissions and dispersion provenance

This document separates the implemented research workflow from the subset that
can be redistributed in this public repository.

## Research workflow

The complete research chain is:

```text
agent decisions and OSM routes
  → link travel, speed, and idling activity
  → MOVES4-derived running and idling emission factors
  → hourly link-level pollutant mass
  → private AERMOD dispersion integration
  → Census-block receptor estimates
  → demographic allocation and factorial inference
```

### Vehicle activity

The agent-based model records delivery-van and customer pickup movement on the
street network, including distance, time-varying speed, parking/service events,
and idling. Carrier and customer travel are retained in the same emissions
accounting boundary. Moving-edge distance and pollutant mass are prorated by
simulated travel time when an edge crosses a clock-hour boundary, including the
midnight rollover, so hourly source arrays reconcile with daily totals.

### MOVES4-derived factors

The simulation uses speed-dependent factors derived from the U.S.
Environmental Protection Agency's Motor Vehicle Emission Simulator (MOVES4).
Passenger cars and delivery vans use separate running-factor tables. The model
interpolates between speed bins and multiplies the resulting rate by link
distance.

- moving-factor unit: kilograms per vehicle-mile;
- van idling-factor unit in the simulation: kilograms per second;
- reported pollutants: CO2, NOx, and PM10; and
- interpolation: piecewise linear between configured speed bins, with speeds
  outside the table clipped to its supported range.

The public code consumes derived factors; it does not invoke MOVES4 or recreate
the regulatory input database. A scientifically reproducible rerun must record
the MOVES version, geographic and calendar scope, vehicle/source types, fuel and
technology assumptions, road type, temperature and humidity inputs, process
coverage, aggregation query, unit conversions, and checksum of the exported
factor table. Values in `Config` are model inputs, not universal emission
constants or a regulatory inventory.

### Private AERMOD integration

The research workflow includes an implemented AERMOD stage that converts
hourly roadway NOx sources into receptor-level estimates using city-specific
inputs. That integration is maintained outside this public extraction because
its meteorological, source, and related configuration inputs include
proprietary material that cannot be redistributed.

Accordingly, this repository does **not** contain:

- the private AERMOD runner or executable;
- proprietary meteorological and preprocessing inputs;
- research source/receptor files or complete run configurations;
- raw link-level trajectories; or
- block-level concentration surfaces.

The aggregate tables under [`../results`](../results) preserve finalized
research summaries without exposing those inputs or surfaces. They are evidence
of the archived experiment, not a public reproduction bundle for the AERMOD
stage. The repository must not be cited as distributing AERMOD, its inputs, or
individual concentration estimates.

## Public spatial allocator

`src/zip_abm/exposure/exposure.py` contains a lightweight exponential
distance-decay allocator for transparent demonstrations and pipeline tests. It
maps link emissions to nearby block centroids and then allocates the resulting
burden by within-block demographic shares.

That public allocator is an exposure proxy. It is not an atmospheric dispersion
model, does not reproduce the private AERMOD calculations, and cannot regenerate
the archived concentration stage. It is retained because it makes the spatial
allocation interface inspectable without publishing restricted inputs.

## Interpretation limits

- Modeled emissions and receptor estimates are not ambient monitoring data.
- Demographic allocation represents a relative spatial burden, not inhaled dose
  or a clinical health endpoint.
- Background pollution, indoor infiltration, time activity, and personal
  mobility are not represented by the public aggregate tables.
- The one-day, ten-seed experiment does not propagate meteorological,
  emissions-factor, demographic, or structural model uncertainty.
