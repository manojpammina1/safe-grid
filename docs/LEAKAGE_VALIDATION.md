# Leakage audit: completed 2024 validation

All seven cells use the same 339826 training and 174403 validation rows across
20 BAs. Training is 2022-01-08 through 2023-12-31; selection is local-calendar
2024 only. No registered 2025/2026-Jan-Oct BA holdout target values were accessed. Neural arms average five
seeds within BA before taking the BA median; tree arms have one seed.

DF-in and observed weather are availability-oracle diagnostics. The primary
forecast-time-valid cell is DF-out plus archived HRRR forecast weather. The
EIA forecast is a late-available reference, not a primary input. nMAE divides
MAE by mean training load; earlier v5 gate values used validation means.

## Median BA nMAE (%)

| cell | centralized | ditto | fedavg | local | local_lgbm | pooled_lgbm |
|---|---|---|---|---|---|---|
| dfin_wfcst | 3.512 | 3.069 | 3.686 | 2.962 | 3.049 | 3.035 |
| dfin_wnone | 3.512 | 3.145 | 3.615 | 3.018 | 3.093 | 3.109 |
| dfin_wobs | 3.380 | 2.943 | 3.564 | 2.888 | 2.905 | 2.936 |
| dfout_wfcst | 4.463 | 4.275 | 5.808 | 4.279 | 3.945 | 4.165 |
| dfout_wnone | 5.770 | 5.288 | 6.022 | 5.300 | 4.921 | 4.907 |
| dfout_wobs | 4.326 | 3.914 | 5.584 | 3.898 | 3.615 | 3.774 |
| legacy_rowshift | 3.397 | 2.888 | 3.570 | 2.702 | 2.872 | 2.896 |

## Primary-cell harm shares

Any increase over local LightGBM and a separate greater-than-2% error increase:

| BA | arm | harm_share_vs_local_lgbm | harm_share_gt2pct_vs_local_lgbm |
|---|---|---|---|
| 48 | centralized | 0.9500 | 0.9500 |
| 50 | ditto | 0.9500 | 0.9500 |
| 54 | fedavg | 1.0000 | 1.0000 |
| 56 | local | 0.8000 | 0.7500 |
| 58 | local_lgbm | 0.0000 | 0.0000 |
| 60 | pooled_lgbm | 0.8000 | 0.7000 |

## Paired effects for local LightGBM

Numerator/denominator nMAE within BA, then the BA median and 10000-resample
percentile interval (seed 2026). Values below one favor the numerator.

| BA | effect | median | ci_lower | ci_upper |
|---|---|---|---|---|
| 0 | DF_wobs | 0.7634 | 0.6947 | 0.8787 |
| 1 | DF_wfcst | 0.7471 | 0.7076 | 0.8655 |
| 2 | DF_wnone | 0.6067 | 0.4887 | 0.7193 |
| 3 | weather_oracle_dfin | 0.9745 | 0.9289 | 0.9855 |
| 4 | weather_oracle_dfout | 0.9701 | 0.9162 | 0.9874 |
| 5 | weather_value_dfin | 0.9842 | 0.9496 | 1.0087 |
| 6 | weather_value_dfout | 0.7848 | 0.7576 | 0.8257 |
| 7 | lag | 0.9969 | 0.9929 | 1.0006 |

## Claim aggregation for the fixed primary-selected LightGBM arm

Positive percentages indicate improvement over the EIA reference. These are
recomputed comparisons on the revised protocol, not an exact replication of
the previous 25.3% headline with its original model and preprocessing.

| BA | cell | pooled_improvement_pct | median_ba_improvement_pct | bas_beating_df |
|---|---|---|---|---|
| 0 | dfin_wobs | 34.645 | 27.365 | 18 |
| 48 | dfin_wfcst | 32.478 | 26.874 | 17 |
| 96 | dfin_wnone | 31.654 | 24.543 | 15 |
| 144 | dfout_wobs | 5.218 | -0.145 | 10 |
| 192 | dfout_wfcst | 0.701 | -9.593 | 8 |
| 240 | dfout_wnone | -24.552 | -37.421 | 6 |
| 288 | legacy_rowshift | 34.980 | 27.349 | 18 |

## Forecast-quality sensitivity

Flags use missing/nonpositive operator forecasts and daily EIA MAE above five
times each BA's median noninvalid training-day EIA MAE. They are never used
for fitting or selection. All 20 BAs remain in the screened evaluation. In the sensitivity table below,
`median` is the nMAE fraction (0.01 means 1%); harm shares are proportions.

| BA | arm | screen | median | harm_share_vs_local_lgbm |
|---|---|---|---|---|
| 48 | centralized | all | 0.0446 | 0.9500 |
| 49 | centralized | quality_screened | 0.0441 | 0.9500 |
| 50 | ditto | all | 0.0427 | 0.9500 |
| 51 | ditto | quality_screened | 0.0427 | 0.9500 |
| 54 | fedavg | all | 0.0581 | 1.0000 |
| 55 | fedavg | quality_screened | 0.0572 | 1.0000 |
| 56 | local | all | 0.0428 | 0.8000 |
| 57 | local | quality_screened | 0.0427 | 0.8000 |
| 58 | local_lgbm | all | 0.0395 | 0.0000 |
| 59 | local_lgbm | quality_screened | 0.0370 | 0.0000 |
| 60 | pooled_lgbm | all | 0.0416 | 0.8000 |
| 61 | pooled_lgbm | quality_screened | 0.0411 | 0.8000 |

## Primary-cell training budgets

All neural caps are 30 epochs per BA; Ditto counts both passes (2 global plus
1 personal per round). Actual selected counts and executed work vary.

| Arm | Seeds | Selected unit | Selected range | Max epochs/BA | Executed gradient steps (sum seeds) | Selected-fit task seconds (sum seeds) |
|---|---|---|---|---|---|---|
| centralized | 5 | epoch | 7-22 | 30 | 96944 | 423.56 |
| ditto | 5 | round | 3-10 | 30 | 180765 | 561.11 |
| fedavg | 5 | round | 1-9 | 30 | 124527 | 484.04 |
| local | 5 | epoch | 1-10 | 30 | 48460 | 220.30 |
| local_lgbm | 1 | tree | 500-tree cap | n/a | n/a (tree learner) | 34.29 |
| pooled_lgbm | 1 | tree | 500-tree cap | n/a | n/a (tree learner) | 31.26 |

## Reference correction and limits

All 24 legacy-cell scoring originals are preserved under
`outputs/leakage/reference_corrections/`. The corrected scoring artifacts use
one common timestamp-based seasonal comparator and training MASE denominator.
Model predictions and model nMAE are unchanged; only the seasonal comparator
itself and reference-dependent metrics change.

The neural DF contrast also changes the residual anchor from EIA forecast to
seasonal naive, as specified. The tree contrast has no such residual anchor.
The legacy-lag cell reconstructs row dropping, duplicated civil-hour handling
and unrestricted row-shift lags, so it is an old-pipeline contrast rather than
a pure DST treatment. Forecast and observed weather also differ in grid/station
representativeness. Per-cell validation tuning is part of each comparison.

These intervals describe validation selection data. No holdout superiority,
causal effect, first-method priority, formal privacy or economic claim follows.
Raw tables, every grid candidate, durations, per-BA metrics and predictions
remain in `outputs/leakage/`; the final small evidence export is versioned under
`reports/validation_b/` after all workstreams pass verification.
