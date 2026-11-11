# Cold-start validation protocol and gate

This is development on local-calendar 2024 only. H1 (2025) and H2
(2026-01 through 2026-10) remain sealed. Both runners call the holdout guard
before opening a dataset; scoring runs require separate approved configuration.

## Target and donor data

The primary cell is `dfout_wfcst`. Every one of the 20 BAs is held out of
donor pretraining. Its other 19 BAs supply data available before onboarding.
The four onboarding dates are January 1, April 1, July 1 and October 1, 2024.
Each target has 30, 90 or 365 immediately preceding local calendar days;
the hourly interval must have ended at least one hour before the origin.
Consequently the final hour-start before midnight is not yet available.
The target's first seven history days provide timestamp-based lag warmup;
they are not supplemented with target observations preceding the k-day window.
Missing raw observations, legal history hours and fitted rows are logged separately.

Each evaluation window contains 56 local calendar days. Models are not refit
during this window. Demand lags can use observations published by each subsequent
daily origin. Train-only per-client feature/residual scaling is used; the
target's scaler uses only its available k-day fitting data. Its nMAE denominator
is mean raw available k-day load. MASE uses mean training absolute 168-hour
seasonal error. Peak-hour error is elapsed UTC hours between the actual and
predicted maxima within each local day.

## Fitting and selection

"Zero-shot" here means no model-weight updates. It still uses the target's
label-derived feature/residual normalization from its available k-day fitting
history; it is not a zero-target-observation experiment. Shared preprocessing
and normalization costs are outside the per-variant fit/inference timers.

Donor pooled and FedAvg models reuse the learning rates and fixed selected
epoch/round counts of the primary full-history validation cell. This applies
the selection rule without early stopping on the future target evaluation window.
The selected realized budgets can differ across arms and are reported explicitly;
federation cost is therefore a protocol comparison, not an isolated causal effect
at identical realized gradient counts. The target is absent from both donor arrays
and pretraining normalization. Caches are specific to target/date/seed/arm/budget,
cohort SHA-256 and training-source SHA-256, and are reused across k.

Adaptation selection uses seed 0 across all targets, dates and k values.
Local LightGBM searches leaves {31,63} and minimum child counts {20,50};
local MLP searches {1,3,10} epochs. Pooled and federated fine-tuning share
one epoch/LR pair, selected jointly by median BA nMAE across both arms:
epochs {1,3}, learning rate {0.001,0.01}. Proximal fine-tuning selects only
lambda {0.01,0.1,1} at that same epoch/LR pair. Three seeds are then run.
Ditto joining uses five extra rounds, with two global and one personal epoch
per round; all 19 donors continue training and the target's personal copy is scored.

The 11 arms are local LightGBM, local MLP, pooled zero-shot/fine-tuning,
FedAvg zero-shot/fine-tuning, proximal fine-tuning, Ditto joining,
the equal-weight local-LightGBM/FedAvg-fine-tuned combination, seasonal naive,
and EIA forecast reference. The combination needs both component fits.
Communication reports donor pretraining, incremental target onboarding and
continuing-donor traffic separately. Pooled raw-array bytes are not serialized
network traffic. Time totals sum measured task durations under parallel execution;
they are not isolated latency or total elapsed wall time.
Model traffic is computed payload accounting, not a metered network experiment.
Hybrid timing separately reports its measured averaging arithmetic and the two
required component adaptation times; inclusive comparisons must include both.

Local-best switches to local MLP only for a greater-than-2% validation median
improvement. Best federated and personalized arms are selected globally per k,
not separately for each BA. Paired ratios are formed at each BA/k/onboarding
after averaging seeds; onboarding ratios are averaged within BA before BA
medians and 10,000-resample intervals (seed 2026). H3 also averages over k
within BA. Gain harm means ratio <0.98; error-ratio harm and any-error harm
are labeled separately. Holm covers H1, H2@30, H2@90 and H3 jointly.
All validation confidence intervals and p values are descriptive after selection.

Load/history/climate associations are descriptive only. Climate distance is
the mean across 19 donors of RMS differences between 12 UTC-month mean
training HRRR temperature profiles (2022-2023), in Celsius. No additional
model selection depends on these descriptors.

## CPU execution

Each neural worker uses one Torch CPU thread. Independent folds run in separate
processes. Worker defaults reserve four logical CPU threads, six GiB of available
memory and approximately three GiB per loaded worker, with a ceiling of 24.
Windows committed-memory headroom is checked as well as available physical RAM.
Completed predictions and donor fits survive a restart. Parquet reads project
only the active feature tier and scoring fields. Donor pretraining can run ahead
of target-adaptation selection with `--pretrain-only`; its cache keys are identical.
For example, `--pretrain-only --seed-start 1 --seeds 2` prepares seeds 1 and 2
while the disjoint seed-0 adaptation sweep runs.

The final validation phase used 24 workers after measuring approximately
1.5 GiB private memory per optimized worker. Start the process with
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1` so
numerical-library pools do not multiply across workers. Torch and LightGBM
also use one thread per fit. The setting affects execution throughput, not
model selection or the number of training passes.

An initial concurrent batch exhausted Windows commit memory. Completed fits were
retained; 13 unfinished non-Ditto seed jobs and one incomplete Ditto tuning grid
were resumed at lower concurrency. No missing result is treated as a model score.

## CS.7 gate (April 1, k=30, seed 0)

This small gate uses the fixed v5 cap (30 pooled epochs, ten FedAvg rounds,
learning rate 0.01), three target fine-tuning epochs at 0.001 and proximal
lambda 0.1. It is separate from the later full-history-selected donor profile.
The median pooled-fine-tuned/local-LightGBM ratio is **0.9956066776641082**;
**8 of 20** BAs improve by at least 5%. The gate **fails** its 0.95 median
and at-least-12-BA criterion. The specification explicitly calls for full
validation even after a failed gate, to assess the negative-result version.
Whether cold start remains a headline contribution is an author decision.

Actual per-BA nMAE and ratios are in
`outputs/cold_start_gate/val/gate_per_ba.csv`; the machine-readable decision is
`outputs/cold_start_gate/val/gate_summary.json`. All gate predictions, donor
cache manifests and fit budgets remain under `outputs/cold_start_gate/`.

| BA | Local LightGBM nMAE (%) | Pool FT | Fed FT | Proximal FT | Pool/local ratio |
|---|---:|---:|---:|---:|---:|
| AZPS | 10.833 | 10.394 | 6.438 | 6.457 | 0.9595 |
| BPAT | 2.888 | 4.215 | 6.635 | 6.628 | 1.4596 |
| CISO | 4.292 | 6.148 | 4.428 | 4.431 | 1.4325 |
| CPLE | 12.430 | 7.594 | 6.136 | 6.143 | 0.6110 |
| DUK | 8.206 | 5.703 | 5.577 | 5.572 | 0.6950 |
| ERCO | 9.512 | 5.023 | 5.486 | 5.485 | 0.5281 |
| FPC | 10.514 | 7.245 | 7.088 | 7.095 | 0.6891 |
| FPL | 9.940 | 9.650 | 6.704 | 6.715 | 0.9708 |
| ISNE | 9.002 | 15.748 | 11.944 | 11.945 | 1.7495 |
| LGEE | 7.826 | 10.101 | 13.187 | 13.202 | 1.2907 |
| MISO | 5.922 | 13.032 | 18.511 | 18.590 | 2.2006 |
| NEVP | 11.362 | 4.429 | 4.039 | 4.043 | 0.3898 |
| NYIS | 5.038 | 12.081 | 22.412 | 22.448 | 2.3981 |
| PACE | 3.533 | 4.008 | 17.687 | 17.636 | 1.1346 |
| PJM | 5.091 | 7.323 | 10.179 | 10.197 | 1.4384 |
| PSCO | 5.120 | 7.645 | 16.725 | 16.774 | 1.4931 |
| SOCO | 10.561 | 5.470 | 4.685 | 4.689 | 0.5179 |
| SRP | 14.303 | 5.188 | 6.837 | 6.839 | 0.3627 |
| SWPP | 8.126 | 8.292 | 7.119 | 7.136 | 1.0204 |
| TVA | 8.150 | 7.239 | 6.121 | 6.134 | 0.8883 |

Validation checks: the complete isolated suite passed 140 tests (two existing
NumPy horizon warnings). Focused cold-start/tier/resource regression checks
passed all 23 tests after the final CLI and reference-projection changes.
