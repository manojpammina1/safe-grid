# Paper B development protocol

Build with `python -m scripts.build_data --config-name eia930_v5`. The
configuration pins Zenodo record 23856424 (99.0.0) and the MD5 for each
half-year archive. The output paths must be unused.
[Pinned EIA-930 release](https://zenodo.org/records/23856424)

The data builder uses the UTC interval start from EIA's original UTC
interval end. Each BA receives its own complete UTC calendar bounded by
local reporting dates. Calendar features and split membership use that BA's
reporting clock. A local DST day can contain 23 or 25 hourly intervals.

The forecast origin is local midnight at the start of the target day.
Demand availability is modeled with the documented publication lag. Historical
as-of demand vintages are not reconstructed from this retrospective archive;
the protocol therefore does not establish an exact real-time ingestion guarantee.
Demand lags use exact UTC offsets and must be published by the origin.
The default publication delay is one hour after the source interval ends.
Missing or unavailable lag 24 and 48 inputs use the observed 168-hour
reference during model preparation. Rows without a valid target or seasonal
reference stay in the calendar artifact and are excluded from scoring by
all six arms. The EIA operator forecast is a comparator field only.

The development parquet contains train and validation only. H1 and H2
coverage is based on unique reported UTC timestamps from a BA and timestamp
column projection. It cannot establish completeness of demand values.
The cohort excludes a BA when over 5% of the expected hours are absent in
any split.

The evaluation reader checks author approval before any holdout parquet
read. H1 needs a preregistration file and a freeze JSON with
`approved: true` and its `prereg_sha256`. H2 also needs an H1 receipt
with `split: H1`, `status: complete`, and the same hash.

The base v5 gate uses T0. The novelty study's primary cell is
`dfout_wfcst`, with HRRR forecast weather; DF-in and observed-weather
cells are availability-oracle diagnostics. All eight station changes
were approved by the author, and publication configurations enable the
six added mappings plus the corrected PACE and DUK stations. Weather
builds reject proxies and enforce the strict coverage checks.

The validation gate fixes seed 0 and a maximum of 30 epochs per BA for
all neural arms. Ditto spends two epochs on the global copy and one on
the personal copy per round. Local models select on their own validation
nMAE. The pooled and federated arms select on median per-BA validation
nMAE. The reported gradient steps include all executed passes.
