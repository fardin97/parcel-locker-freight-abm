# Curated aggregate results

These tables expose the principal research findings without publishing people,
orders, routes, facilities, scenario-level traces, concentration surfaces, or
proprietary model inputs.

| File | Unit of observation | Purpose |
|---|---|---|
| `factorial_effect_summary.csv` | City × factorial effect | Median design-variance shares and FDR-supported outcome counts |
| `main_factor_tradeoffs.csv` | Context × main-factor endpoint | System NOx and marginal burden-disparity contrasts with confidence intervals and exact-test q-values |
| `cross_city_transferability.csv` | Factorial effect | Agreement of matched context–group endpoints between cities |
| `simulation_qc.csv` | City | Completeness and numerical mass/share-balance checks |

`SOURCE_MANIFEST.csv` records the logical source archive, original filename,
SHA-256 checksum, and any transformation. The first three tables preserve the
source rows and numeric precision. `simulation_qc.csv` pivots selected aggregate
checks from the two city summaries without rounding.

## Interpretation boundary

- Percentage-point outcomes compare a demographic group's share of allocable
  modeled burden with its population share; they are compositional and are not
  independent counts of people harmed or helped.
- System NOx is a simulation output, not a measured inventory.
- The research workflow's AERMOD stage and concentration surfaces are not
  distributed here because their implementation depends on private,
  proprietary inputs. See [`../docs/EMISSIONS_PROVENANCE.md`](../docs/EMISSIONS_PROVENANCE.md).
- The six ZCTAs are contrasting case studies, not representative citywide
  samples. Ten matched seeds quantify Monte Carlo variation for one modeled day
  and do not propagate meteorological, behavioral, Census, or parameter-source
  uncertainty.
