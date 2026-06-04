# EIA-930 v1 Dataset Card

**Version:** v1  
**Created:** Phase 1, Week 3  
**Build command:** `python scripts/build_data.py --config-name eia930_v1`

## Sources

Two interchangeable data paths, selected by `source` in the data config:

| Source (`source:`) | URL | License | Notes |
|--------|-----|---------|-------|
| `bulk_csv` **(default)** | https://zenodo.org/records/14252683 (PUDL Raw EIA-930, archived from https://www.eia.gov/electricity/gridmonitor/) | U.S. Government Works (public domain) | Six-month consolidated CSVs, md5-verified, no API key, ~1 download/half-year |
| `api` | https://www.eia.gov/opendata/ | Free with API key | EIA Open Data API v2; frequently rate-limited / returns 503/504 on hourly pulls |

The default `bulk_csv` path is preferred for reproducible builds: it is the same
underlying EIA Form 930 data, served as static public-domain files, and is far
more reliable than the JSON API.

## Scope

- **Geography:** Top 20 U.S. balancing authorities by {ranking_year} annual demand
- **Period:** 2022-01-01 → 2024-11-30 (hourly, local time; Zenodo v11 has no Dec 2024 half-year)
- **Fields:** `demand`, `demand_forecast`, `net_generation`, `total_interchange`

## Bulk CSV path (default)

- Archive: Zenodo record `14252683` (PUDL v11.0.0), one ZIP per half-year
  (`eia930-{YYYY}half{1,2}.zip`), each containing a `*-balance.csv` page.
- Columns used: `Balancing Authority`, `Local Time at End of Hour`,
  `Demand (MW)`, `Demand Forecast (MW)`, `Net Generation (MW)`,
  `Total Interchange (MW)` (raw reported values, not adjusted/imputed).
- Timestamps: EIA reports **local end-of-hour**; we subtract one hour to store
  local **start-of-hour** `timestamp`, matching the API path.
- Cache: ZIPs cached under `data/raw/eia930/` and md5-verified against the
  Zenodo datapackage before use (skipped on re-runs).

## API path (`source: api`)

`GET /v2/electricity/rto/region-data/data/` — facets `respondent` (BA code),
`type` (D, DF, NG, TI). Resilient fetch splits date ranges on failure and aborts
after 8 consecutive failures (EIA outage), recommending `source: bulk_csv`.

## Gap handling

- Missing hours flagged in validation report when >1% of expected hours absent
- Linear interpolation for weather gaps (Phase 1 Week 4 — NOAA join)

## Validation

- **Bulk path:** per-BA, per-month hour-coverage check (observed vs. calendar
  expected hours) + monthly demand sums. The bulk CSV is the EIA source of
  record, so cross-checking against the EIA monthly API would be circular.
- **API path:** monthly demand sum(hourly) vs EIA `frequency=monthly` totals,
  tolerance <1% per BA.
- Report: `data/processed/eia930_v1_validation.json`

## Redistributability

Processed parquet may be committed or published under Apache 2.0 code license.
The bulk source files are public domain (U.S. Government Works) and may be
redistributed; cached ZIPs and processed parquet are git-ignored by default.

## Changelog

- **v1 (Phase 1):** Top-20 BA hourly build. Default source switched to the
  PUDL/Zenodo bulk six-month CSV archive (`source: bulk_csv`) after the EIA
  Open Data JSON API proved unreliable (persistent 503/504/500); the API path
  is retained as `source: api`.
