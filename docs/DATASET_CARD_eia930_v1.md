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

## Weather (featured dataset)

Hourly dry-bulb temperature (`temp_f`, °F) from **NCEI LCD v2** yearly CSVs
(one anchor airport per BA). Source code: `safegrid/data/noaa.py` (`BA_STATION_WBAN`).

| BA | WBAN | GHCN (LCD file id) |
|----|------|---------------------|
| PJM | 13739 | USW00013739 |
| ERCO | 12960 | USW00012960 |
| MISO | 94846 | USW00094846 |
| CISO | 23234 | USW00023234 |
| NYIS | 94728 | USW00094728 |
| ISNE | 14739 | USW00014739 |
| SWPP | 13985 | USW00013985 |
| TVA | 13897 | USW00013897 |
| DUK (Charlotte Douglas) | 13881 | USW00013881 |
| SOCO | 13874 | USW00013874 |
| AECI | 13985 | USW00013985 |
| PACE (Salt Lake City) | 24127 | USW00024127 |
| PACW | 24233 | USW00024233 |
| FPL | 12839 | USW00012839 |
| FPC | 12842 | USW00012842 |
| AZPS | 23183 | USW00023183 |
| LDWP | 23174 | USW00023174 |
| BANC | 23230 | USW00023230 |
| PSEI | 24233 | USW00024233 |
| SC | 13721 | USW00013721 |
| BPAT (Portland International) | 24229 | USW00024229 |
| CPLE (Raleigh–Durham) | 13722 | USW00013722 |
| LGEE (Louisville International) | 93821 | USW00093821 |
| NEVP (Las Vegas) | 23169 | USW00023169 |
| PSCO (Denver International) | 03017 | USW00003017 |
| SRP (Phoenix Sky Harbor) | 23183 | USW00023183 |

**v1 limitation:** single station per BA (no 1–3 station distance weighting).

The archived featured parquet has 499,138 rows. The earlier builder filled
unmapped BAs and missing weather with a seasonal proxy, so non-null temperature
does not establish observational coverage. New builds reject synthetic weather,
unmapped BAs, and any BA with over 2% unmatched weather hours.

The author approved these six station additions and the DUK and PACE
replacements on 2026-11-10. Publication data configurations enable
`noaa_enable_proposed_stations`. Charlotte Douglas replaces Atlantic City,
which the earlier code had incorrectly labelled Charlotte. Salt Lake City
replaces Spokane for PACE. The Global Hourly fallback identifiers are checked
against NOAA's station inventory. [NOAA station inventory](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv)

## Gap handling

- Missing hours flagged in validation report when >1% of expected hours absent
- NOAA observations join on the original EIA UTC hour when available. Short
  weather gaps may carry forward the previous observation for at most three hours.
- When the LCD METAR subset exceeds 2% unmatched hours, the same station's
  annual ISD archive supplies additional observations before the coverage check.
  UTC timestamps and temperatures come from the fixed-width mandatory fields.
  Quality flags 0, 1, 4, 5, and 9 are accepted under NOAA's passed-check definitions.
  Coverage reports record the number of ISD observations used. [ISD format](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)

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
