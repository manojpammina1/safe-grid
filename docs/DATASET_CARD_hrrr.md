# Development HRRR forecast-weather card

Verified on 2026-11-10 through 2026-11-11 (America/New_York). No EIA 2025/2026 targets were read
for this work. Availability sampling uses weather-object headers only.

## Source, rights and extraction

The [NOAA HRRR AWS registry](https://registry.opendata.aws/noaa-hrrr-pds/)
identifies the anonymous `noaa-hrrr-bdp-pds` bucket in `us-east-1`, with an
archive from 2014. NOAA permits use of NODD data and requests attribution.
Do not imply NOAA endorsement; identify point extraction and unit conversion
as derived processing. Attribution: NOAA High-Resolution Rapid Refresh (HRRR)
Model, accessed 2026-11-10 through the AWS Open Data registry.

Verified object example:
[12Z 2024-04-01, f18](https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20240401/conus/hrrr.t12z.wrfsfcf18.grib2),
with the matching `.idx` sidecar. Pattern:
`hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2`.
The downloader requires HTTP 206 and a byte range bounded by the
`TMP:2 m above ground` index entry and the next GRIB message. Each extracted
message has byte size, range, MD5 and S3 LastModified logged. Index message
numbers/byte offsets are resolved per file, never hard-coded.

Nearest cells use the active WBAN station coordinates from the verified
[NCEI ISD station inventory](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv).
Twenty nearest-point indices are cached with the GRIB grid-section fingerprint;
a grid change is an error. ecCodes verifies 2 m temperature, extracts kelvins,
and converts to Fahrenheit. `temp_fcst_f`, `hdh_fcst`, and `cdh_fcst` contain
only forecast weather. Observations never fill forecast temperatures.

## Publication timing evidence

Sampling: first and fifteenth of every month in 2024–2025 and January–October
2026, at leads 12, 24 and 36, separately for 12Z and 06Z: 204 files per cycle,
408 successful HTTP responses. Source headers and URLs are retained in
`data/raw/hrrr/availability_2024_2026.csv`.

| Cycle | Files | Median delay from issue (h) | 99th percentile (h) | Maximum (h) |
|---|---:|---:|---:|---:|
| 12Z | 204 | 1.351806 | 3.277556 | 3.783611 |
| 06Z | 204 | 1.347778 | 1.708328 | 3.016944 |

None of the sampled 12Z objects appeared after a BA's following midnight
cutoff. The smallest observed margin was 12.216389 hours for Eastern
daylight-time BAs. Thus the sampled 99th percentile does not require a
global change to 06Z. S3 LastModified describes the archived object; it does
not establish a separate historical ingestion SLA. The pipeline additionally
checks the actual object timestamp for every extracted row, conservatively
rejecting later replacements.

## Origin coverage and fallback rule

For each source day D, the target is the complete local D+1 calendar, including
23/25-hour DST days. Issue and object LastModified must both be no later than
the local-midnight forecast origin. Use 12Z on D; if any required field is
unavailable or late, the entire BA-origin uses the earlier 06Z cycle only.
If that cycle cannot cover the BA-origin within its 48-hour horizon, mark
the origin missing. Never use 18Z, 00Z on D+1, observations or a proxy fill.

The completed development extraction spans source days 2022-01-07 through
2024-12-30 (1089 days), yielding **522720 hourly rows, 20 BAs, and no duplicate
BA/target pairs**. Every row passed both issue-time and LastModified checks
against its origin. The final UTC timestamps extend into 2025-01-01 only to
cover the last hours of **local 2024-12-31**; these are weather fields, not EIA
2025 target values.

| BA | Origins | Earlier-06Z fallbacks | Missing origins | Missing % |
|---|---:|---:|---:|---:|
| AZPS | 1089 | 1 | 0 | 0 |
| BPAT | 1089 | 1 | 0 | 0 |
| CISO | 1089 | 1 | 0 | 0 |
| CPLE | 1089 | 1 | 0 | 0 |
| DUK | 1089 | 1 | 0 | 0 |
| ERCO | 1089 | 1 | 0 | 0 |
| FPC | 1089 | 1 | 0 | 0 |
| FPL | 1089 | 1 | 0 | 0 |
| ISNE | 1089 | 1 | 0 | 0 |
| LGEE | 1089 | 1 | 0 | 0 |
| MISO | 1089 | 1 | 0 | 0 |
| NEVP | 1089 | 1 | 0 | 0 |
| NYIS | 1089 | 1 | 0 | 0 |
| PACE | 1089 | 1 | 0 | 0 |
| PJM | 1089 | 1 | 0 | 0 |
| PSCO | 1089 | 1 | 0 | 0 |
| SOCO | 1089 | 1 | 0 | 0 |
| SRP | 1089 | 1 | 0 | 0 |
| SWPP | 1089 | 1 | 0 | 0 |
| TVA | 1089 | 1 | 0 | 0 |

The single fallback for every BA is source day **2022-08-11**, targeting local
2022-08-12. Some 12Z objects were replaced later: for example f17 has
LastModified **2023-06-30T20:02:10Z**. They are conservatively rejected. The
earlier 06Z files were available on 2022-08-11 (latest required object
07:49:36Z). Each BA uses 24 fallback hours, 480 rows overall. No BA crosses the
2% missing-origin threshold and none is excluded. Detailed counts are retained
in `data/processed/eia930_v5_hrrr_forecasts.coverage.json`; all per-file ranges,
MD5 values, sizes and availability times remain in the resumable raw cache.

## Independent decode check

The full 2024-04-01 12Z f18 surface file was downloaded and all messages
decoded until the 2 m temperature field was found. Ten BA points were sampled
without replacement with NumPy seed 2026: AZPS, TVA, CISO, ISNE, LGEE, ERCO,
BPAT, FPL, FPC, NYIS. Every full-field versus byte-range extraction difference
was exactly 0.0°F (acceptance tolerance 0.1°F).

Full file: 152613293 bytes; SHA-256
`7752e9bc1faf87ece64e7798cc60cc30e1f5702bdda7bc6e5a8aa164ffd776a9`.
Detailed temperatures are in `data/raw/hrrr/spot_checks.json`. This check
validates extraction at ten locations in one field; it does not independently
verify ten distinct forecast cycles.
