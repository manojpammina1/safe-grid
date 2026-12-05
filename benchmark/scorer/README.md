# SAFE-GRID standalone scorer

Install this local directory with `python -m pip install ./scorer` from an exported
release. The scorer does not import the SAFE-GRID training package or require
Torch, LightGBM, source API credentials or Internet access during scoring.

Recompute every released baseline and analysis table with independent CPU jobs:
`python -m safegrid_bench.reproduce --root . --out ../reproduction.json --workers 8`.
Workers return metrics in registry order; each uses one Arrow compute/I/O thread.
No model fitting or selection occurs during reproduction.

```text
safegrid-bench validate baselines/local_lgbm_h1.parquet --split h1_2025
safegrid-bench score baselines/local_lgbm_h1.parquet --split h1_2025 --per-ba per_ba.csv
safegrid-bench score baselines/h1_2025/cold_start/fed_ft.parquet --split h1_2025 --task cold
```

Run from the release directory, or specify `--root`. Full-history comparisons
default to `--cell dfout_wfcst --cohort common`. Use the matching registered cell
for another leakage arm; its local-LightGBM reference changes with the cell.
`--cohort primary` selects the expanded forecast-weather coverage sensitivity.
The registered cold-start track uses the common cohort and all released history
lengths; `--history-days 30` restricts evaluation to the 30-day task.

Predictions require `ba_id`, `target_utc`, `origin_utc`, and finite `yhat`. UTC
timestamps must be timezone-aware. An optional nonnegative integer `seed` column
distinguishes repeated runs. Cold-start predictions also require `k` and the
local-calendar `onboarding` date. Each seed must cover the exact scoring index.
Extra or missing timestamps, wrong origins and duplicate keys are rejected.

The evaluator takes labels and normalization from the release, ignoring any
supplied prediction labels. It reports per-BA nMAE, MAE, training-scaled seasonal
MASE, daily-peak MAE and peak timing error. It averages seed metrics within BA,
and peak metrics use the selected index's eligible hours rather than filling
excluded hours of an incomplete day. The evaluator
then reports BA medians. It does not ensemble seed predictions. Cold-start paired
error ratios are formed per onboarding date after averaging seed metrics, then
averaged within BA. These ratios cannot be replaced by ratios of aggregated
means or by reciprocals of averaged gain ratios.

Harm shares compare to the specified local LightGBM baseline, with both any-error
and greater-than-2% definitions labeled. Ratios within 1e-12 of a threshold
are numerical ties, so CSV round-trip noise cannot make the baseline harm itself.
This does not change the frozen research hypothesis definitions or model scores.
Undefined MASE is reported as missing
when training seasonal error is zero. The main leakage quality screen is optional
and is a diagnostic evaluation filter, never a model-selection operation.

This package is a local development component. Its presence does not imply that
the dataset is public, a DOI exists, or an author or repository owner has approved
publication. Consult the candidate's release-status file and datasheet.
