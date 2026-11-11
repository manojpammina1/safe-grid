# NOAA scoring-weather extraction correction

Found after authorized H1 calendar preparation and before any H1 model predictions
or scoring. All approved validation inputs, settings and checkpoints remain
unchanged. The extended seven-cell cohort reproduces the development inputs exactly.

The current LCDv2 URL already used by SAFE-GRID contains the complete 2025 Phoenix
file. Its raw SHA-256 is
`37d24bb18c1d3056b7d1c87d31f73f38ddc2e72be2adeb1febdf001b8e520486`.
The old decoder lost observations after August because new remarks concatenate
the length prefix and METAR token, for example `MET090METAR`. The word-boundary
requirement rejected those messages. The scoring wrapper inserts a separator at
that prefix and then calls the original UTC decoder. Four actual source rows,
including both 2025 transition dates, are retained in
`tests/fixtures/noaa/lcdv2_2025_prefix_transition.json`.

Scoring extraction explicitly converts Celsius to Fahrenheit. It uses the UTC
clock in each METAR, never an assumed station timezone. LCDv2 bulk-file units are
specified in the [official documentation](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf).

Legacy ISD cannot fill the later gaps: NOAA documents its retirement and the
transition to [GHCNh](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly).
SWPP still had 2.7055% unmatched LCD hours after the prefix correction. The same
approved station, `USW00013985`, has additional real observations in the
[verified NOAA station/year file](https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2025/psv/GHCNh_USW00013985_2025.psv).
These supplied 100 missing hours, reducing the raw missing fraction to 1.5639%.
GHCNh provides UTC components directly. The supplement accepts the same numeric
QC codes as the original ISD decoder, or unflagged observations, and rejects
estimated values. Its units and flags follow the
[GHCNh documentation](https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh_DOCUMENTATION.pdf).

All 20 H1 stations pass the original 2% limit; the maximum is 1.7237%. Forward
filling remains limited to three hours. No station, threshold, feature tier or
model choice changed. No proxy values were introduced. The existing
`isd_filled_hours` coverage field counts real supplements; for this H1 build,
SWPP's 100 fills came from GHCNh. New raw files have URL, size, source-modification
and SHA-256 receipts under `data/raw/noaa/scoring_v2/`; legacy caches are retained.

The frozen `safegrid/data/noaa.py` stays unchanged. The correction is isolated in
`safegrid/data/scoring_weather.py`. Transient network failures are retried and
remain separate from dataset missingness. H2 target access remains guarded by
the overall H1 completion receipt.
