# SAFE-GRID-DA20 datasheet — author-review draft

## Motivation and scope

This operator-scale day-ahead load study evaluates input timing and limited-history
transfer in a single-host federated simulation. It supplies a reproducible
evaluation artifact, not a new federated optimization algorithm. The literature
screening is bounded and does not establish that this is the first such study.
See `evidence/literature/claims_final.md` for supported claim wording.

## Composition

Twenty balancing authorities are fixed in `preregistration.yaml`: AZPS, BPAT,
CISO, CPLE, DUK, ERCO, FPC, FPL, ISNE, LGEE, MISO, NEVP, NYIS, PACE, PJM,
PSCO, SOCO, SRP, SWPP and TVA. The train interval is 2022-01-08–2023-12-31;
validation is 2024, H1 is 2025 and H2 is 2026-01-01–2026-10-31. The first
seven 2022 days supply lag warmup. Split dates use each BA's verified reporting
clock, including fixed-standard-time exceptions; timestamps use UTC.

Hourly demand is mean power in MW. It is not an MWh error measure. Raw task data
retain missing/nonpositive flags and temperature availability. The release data
schema is visible in each Parquet file. Exact evaluation rows are given by the
common and expanded-primary indexes, rather than silently interpolated targets.
Common coverage intersects all seven audit cells, and can be reduced by comparator
or oracle availability. The expanded-primary sensitivity reports this limitation.

## Collection and provenance

The demand/forecast input archive is PUDL Raw EIA Form 930, v99.0.0,
[Zenodo record 23856424](https://doi.org/10.5281/zenodo.23856424).
Its metadata and source MD5s are retained. That DOI identifies the input archive,
not this benchmark. These are retrospectively downloaded/revised demand values;
the original historical demand-release and operator-forecast vintages were not
reconstructed.

Observed temperatures come from NCEI LCD with verified UTC METAR instants, with
same-station ISD/GHCNh supplementation when needed. These are oracle inputs at
target hours. Modern LCD length-prefix decoding, SI-to-Fahrenheit conversion and
the GHCNh quality filter are documented in `evidence/SCORING_WEATHER_FIX.md`.
No seasonal proxy or other station is permitted as a missing-weather substitute.
Forward filling observations is bounded at three hours. Raw missingness above
2% is a weather-build failure, not permission to relax the threshold.

Forecast weather uses NOAA HRRR 12Z on the preceding source day. Byte ranges
select the 2 m temperature field and the nearest station grid point. Only an
earlier 06Z cycle can replace an unavailable/late 12Z origin; later cycles and
observations cannot fill a forecast. Issue and object LastModified timestamps
must precede the forecast origin. `evidence/DATASET_CARD_hrrr.md` records 408
sampled object headers, latency quantiles, full-GRIB spot checks and development
fallback counts. Completed-holdout coverage evidence supplies each year's actual
fallback counts. S3 LastModified is an archival proxy, not an ingestion SLA.

The exact 20 approved station IDs, coordinates and names are in
`evidence/approved_stations.json`; the original source is the
[NCEI inventory](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv).
PACE uses Salt Lake City USW00024127; DUK uses Charlotte USW00013881.
AZPS and SRP share Phoenix USW00023183. Single airport/grid-point weather can
poorly represent geographically large BA footprints. Shared weather and common
regional load patterns also limit independence of BA-level inference.

`evidence/DATASET_CARD_eia930_v1.md` is historical loader documentation. Its old
featured-row count, old proxy descriptions and broad licensing sentence do not
describe this release; this datasheet, protocol, coverage tables and source-specific
licence notice govern the candidate.

## Preprocessing and task

The forecast origin is midnight starting the target local day. The targets are
all real hourly intervals of that day. Demand has a modeled one-hour publication
delay after interval end; at origin, the latest allowed interval start is two
hours earlier. A registered six-hour-delay sensitivity is described in the plan.
Build lags using timestamps and this origin constraint. Do not use a target-day
actual or simply shift a table containing missing rows.

Full-history scaling and seasonal MASE denominators use training data only.
Cold-start scaling uses the target's preceding k=30/90/365 days available at the
cutoff. Its within-history seasonal reference cannot borrow a label before the
legal history boundary. Thus zero-shot means no target weight update, not zero
supervised target observations. Donors exclude the target BA and train only on
preceding history. Scores average seed metrics; they do not ensemble seeds.
Paired ratios are formed per BA/onboarding after seed averaging, then averaged
across onboarding dates within BA, followed by BA medians and bootstrap intervals.
Peak metrics use the eligible hours in the selected index. Days with excluded
hours do not constitute complete-day peak evaluation; use the supplied coverage
and quality indexes when interpreting these measures.

Missing/nonpositive demand is not fabricated. BA exclusion is fixed at more than
5% missing target hours in any split. Coverage tables report this separately from
feature-induced evaluation exclusions. FPC's anomalous EIA forecast days and
SWPP/SRP missingness are inspected through explicit quality/coverage reports,
not outcome-driven BA removal. The EIA quality flag is a diagnostic screen,
calibrated on training data and not used to select model settings.

## Holdout handling and limitations

The exact local plan SHA-256 and approval time are in `author_freeze.json`.
Completed candidates include first target-access and scoring-completion receipts
for both years under `evidence/`; validation prototypes do not contain holdouts.
H2 was guarded until overall H1 completion. Plan bytes retain their original
pending-approval field; the separate signed-off freeze record supersedes that
status without changing the approved hash. This is a local author-approved
freeze, not an independently timestamped public preregistration.

Full-history models remain trained on 2022–2023, without a post-validation refit.
Cold-start donors follow the registered rolling-history design. Hyperparameters,
checkpoints, cohorts and arm choices were fixed on 2024. Validation summaries
after selection are descriptive. Selected federated-arm primary criteria and
the original fixed FedAvg secondary criteria are both retained, with the author's
pre-H1 amendment approval. Unequal realized donor budgets limit causal statements
about the cost of federation. A fixed local/pooled hybrid control is secondary.

The EIA day-ahead forecast can use information after this study's midnight
cutoff. A ratio against it is not a matched-information superiority test. BA
bootstrap intervals do not remove regional dependence. No formal differential
privacy, secure aggregation, utility deployment, metered network savings or
economic benefit is established. Model payload counts are computed simulation
accounting, not measured transfers. No universal or state-of-the-art superiority
claim follows from this restricted model set.

## Intended use, distribution and maintenance

Use for reproducible load-forecasting, timestamp/availability audits and
operator-scale transfer comparisons. Do not use directly for grid dispatch,
billing or individual consumer inference. There is no individual household data
in this BA-level artifact. Release location/DOI, author contact, maintenance
schedule and final benchmark name are UNKNOWN pending author confirmation.
Public distribution awaits author and repository-owner consent and source-licence
sign-off. Consult `LICENSES.md`; this document does not grant pending permissions.
