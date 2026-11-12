# Verified approved holdout evidence

H1 (2025) completed on 2026-11-11; H2 (January–October 2026) completed on
2026-11-12 UTC. Their overall receipts verify 8,831 and 6,671 prediction files,
respectively, under the unchanged approved plan SHA-256
`87cab68c5f8c804ee10f1538beb16a3909f8b948cb8cdafc2eeb0c1f053c7d23`.

These are portable text snapshots of the original output tables and access,
coverage and completion receipts. Each manifest records both the original
runtime file's `source_sha256` and the copy's `sha256`. Copies use canonical LF
line endings for Git portability. Original outputs, predictions and their
byte-level verification receipts remain unchanged under `outputs/holdout/`.
Receipt references to original runtime paths/hashes are not hashes of renamed
or normalized copies. The complete benchmark candidate preserves original
execution evidence and has its own file checksums.

Selection remains frozen. The selected 50/50 local-LightGBM/FedAvg-fine-tuned
hybrid meets the registered 30-day criterion in H1 and its H2 robustness repeat.
The 90-day criterion fails, and full-history Ditto does not beat the fixed local
reference. The 30-day local/pooled hybrid has similar median accuracy; these
data do not establish a federation-specific superiority claim. See the complete
study report for effect ratios, harm definitions, intervals, multiplicity,
original fixed-arm secondary criteria and budget limitations.

All 20 BAs are retained. HRRR has zero missing and zero fallback BA-origins in
both holdouts. The 2026 LCD decoder's matched coverage is low: its missing
fraction is approximately 72–73%. The same approved physical stations' GHCNh
observations fill **105,050 BA-hours**, with no proxy or alternate-station fill.
The old report field `isd_filled_hours` counts these GHCNh BA-hours in this
scoring build. This includes the deliberately shared Phoenix anchor for AZPS
and SRP; it is not a count of unique physical station observations. The exact
LCD decoding/availability cause is UNKNOWN here, so no claim is made that the
LCD archive itself ended. After same-station supplementation, the largest
per-BA missing fraction is 1.137766% before bounded forward filling and
0.424949% afterward, within the unchanged 2% build rule.

An initial H1 verification attempt failed because renaming an existing task
origin duplicated the weather-origin column. The checker was fixed to project
explicit fields and reject disagreements between origin aliases. Models and
predictions were not rerun or changed. H2 stayed sealed until corrected overall
verification passed. The complete isolated suite then passed 171 tests, with
two existing NumPy warnings; the latest log is in `reports/holdout_preparation/`.

No push, public deposit or publication has occurred. Author metadata, final
benchmark name, source-licence sign-off, an authenticated Zenodo draft/DOI and
repository-owner public-release consent remain pending.
