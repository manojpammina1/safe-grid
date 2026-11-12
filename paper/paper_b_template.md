# Input timing and cold start transfer in day ahead balancing authority load forecasting

## Abstract

Day-ahead load forecasting requires an explicit information cutoff. We audit
operator-forecast inputs, observed versus archived forecast weather, and lag
definitions across 20 U.S. balancing authorities. Seven input conditions compare
local and pooled LightGBM/MLPs, FedAvg and corrected Ditto. Selection uses 2024;
an approved local plan is frozen before 2025 evaluation and guarded 2026
robustness testing. Leave-one-authority-out onboarding uses 30, 90 and 365 days
of target history. The selected hybrid averages local LightGBM and fine-tuned
FedAvg forecasts. {{ABSTRACT_RESULTS}}
The contribution is an auditable empirical evaluation rather than a new
optimizer. Operator forecasts have potentially later information, federation
is simulated on public data, and a private standalone-scoring benchmark candidate
awaits publication approval and a DOI.

## Introduction

Day-ahead forecasting requires an explicit information cutoff. A target-hour
observed temperature can be useful for retrospective modeling without being an
available forecasting input. An operator forecast can also contain information
published later than a research model's cutoff. Treating either as an ordinary
input can make a performance comparison difficult to interpret. Missing rows
and daylight-saving transitions create a separate problem when a row shift is
treated as a fixed elapsed-time lag.

We study these issues jointly at balancing-authority scale. The first question
is how an otherwise common evaluation changes across operator-forecast input,
weather and lag definitions. The second is whether transfer helps a target
authority with limited history, and whether any benefit is specific to
federation or personalization. We retain strong local and pooled tree controls
and report the authorities harmed as well as the median improvement.

The contribution is empirical and protocol-specific. We introduce neither
FedAvg nor Ditto, and do not claim a generally new cold-start or decomposition
method. A positive median transfer effect alone would not establish a
federation-specific advantage. The fixed local/pooled hybrid is therefore
reported alongside the selected local/federated hybrid.

## Related work

Load-transfer and limited-history forecasting have direct precedents in
[BuildingsBench](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf),
[Moon et al.](https://doi.org/10.3390/en13040886), and
[Hooshmand and Sharma](https://doi.org/10.1145/3307772.3328284).
These establish that donor-based load transfer and strong tree comparisons are
not new contributions. [Taik and Cherkaoui](https://doi.org/10.1109/ICC40277.2020.9148937),
[Widmer et al.](https://doi.org/10.1016/j.egyai.2023.100253),
[Briggs et al.](https://doi.org/10.1109/OAJPE.2022.3206220), and
[Barja-Martinez et al.](https://doi.org/10.1109/TIA.2024.3462668)
provide household-level precedents for federated training, personalization and
limited-history comparisons. [Ristovska et al.](https://doi.org/10.1016/j.egyai.2026.100815)
also separate federation and personalization contributions at building scale.
Changing a decomposition from differences to ratios does not by itself create
a new general concept.

[Fay and Ringwood](https://doi.org/10.1109/TPWRS.2009.2038704) previously
examined weather forecast error in system-load prediction. Our weather analysis
extends that question to the specified operator-scale factorial protocol,
including archived object timing and federated arms. The present bounded
literature search does not establish priority or an absence of competing work.
In particular, the potentially close Tang et al. paper identified in the
screening log could not be inspected in full and is not used for a negative
claim about its methods. Search dates, retrievable counts, full-text verification
and overlap notes accompany the study evidence.

## Data and forecast task

We use the fixed 20-authority cohort in the approved plan and the PUDL raw
EIA-930 archive, [v99.0.0, record 23856424](https://doi.org/10.5281/zenodo.23856424).
This DOI identifies the input archive, not a SAFE-GRID deposit. The fitting
period is 2022-01-08 through 2023-12-31; validation is 2024; the primary holdout
is 2025; robustness covers January through October 2026. The first seven 2022
days provide lag warmup. Demand is hourly mean power in MW, so MAE is reported
in MW rather than MWh.

The origin is midnight starting each target local day, using the authority's
verified reporting clock. Targets are the actual hourly intervals in that day,
including 23/25-hour daylight-saving days where applicable. Stored timestamps
are UTC interval starts. A modeled one-hour delay after interval end means
that an interval start must be at least two hours before origin to be usable.
Timestamp lags use this constraint. The study does not reconstruct historical
as-published demand or operator-forecast vintages; retrospective revisions are
a limitation.

The EIA day-ahead forecast is a reference with potentially later information
than this midnight cutoff. It is excluded from primary model inputs. Forecast
weather uses NOAA HRRR 12Z from the preceding source day, sampled at the nearest
grid point to each approved station. Only the earlier 06Z cycle can replace an
unavailable or late cycle. Issue and archived LastModified timestamps are
checked against origin. Sampling of 408 objects across 2024–2026 supports the
availability assessment, but an archive timestamp is not a historical ingestion
service guarantee. Observed NCEI weather is an explicitly labeled oracle.
Same-station ISD/GHCNh observations can supplement LCD; no synthetic temperature
or station substitution fills forecast weather. The approved single stations,
including the shared Phoenix anchor for AZPS/SRP, are documented in the datasheet.

Missing or nonpositive targets remain unavailable rather than being fabricated.
The fixed BA exclusion rule is more than 5% missing target hours in a split.
Weather coverage must satisfy the separate 2% rule. A common eligible index
holds scoring rows fixed across all seven cells. Because that intersection can
exclude rows solely because an oracle or comparator is unavailable, an expanded
primary-coverage sensitivity is also reported. A training-calibrated EIA
forecast quality flag defines a diagnostic screen; it does not select models.

## Experimental design

The audit crosses inclusion/exclusion of the EIA forecast with observed,
forecast or absent weather, plus a legacy row-shift cell. The primary cell is
DF-out with forecast weather. DF-in and realized target-hour weather are
diagnostic information conditions, not deployable primary results.
The six learned arms are local/pooled LightGBM, local/pooled MLP, FedAvg and
Ditto. Neural arms use five seeds; tree/comparator arms are single-seed.
Each arm/cell's settings and checkpoint are selected on its validation
objective without requiring a favorable federated result. Maximum exposure
rules, realized epochs/steps and the additional Ditto personal passes are
reported; equal nominal caps should not be mistaken for identical compute.
The residual MLP uses the weekly naive base in DF-out cells and the EIA
forecast base in DF-in diagnostic cells. Ditto uploads the ordinary global
pass weights for aggregation and retains separate persistent personal states.
The underlying algorithms follow
[McMahan et al.](https://proceedings.mlr.press/v54/mcmahan17a.html) and
[Li et al.](https://proceedings.mlr.press/v139/li21h.html).

The primary MLP has 14 inputs, 64/32-unit ReLU hidden layers and a scalar
residual output, with training-fitted per-BA z-scaling of features and residual
targets, Adam and batch size 256.
The shared maximum exposure is 30 epochs per BA: up to ten FedAvg rounds with
three local epochs; Ditto divides each round into two global-pass and one
personal-pass epoch. Validation selects the actual stopping checkpoint, so
realized steps differ. Primary learning rates are 0.01 for local/FedAvg/Ditto
and 0.005 for pooled MLP; Ditto's selected penalty is 0.01. Primary LightGBM
uses the median quantile objective, 500 trees, learning rate 0.05 and column
sampling fraction 0.8, with 31 local or 63 pooled leaves. The pooled tree has
a BA indicator. All cell-specific settings and per-seed checkpoints accompany
the frozen plan rather than being selected again on a holdout.

Cold start holds out one target authority from all 19 donors. Target history
is the preceding k=30/90/365 local days subject to publication timing. Actual
available history hours and usable fitting targets are reported separately:
lag warmup means that k days is not k complete days of fitting targets.
Each onboarding scores 56 days without refitting. There are four quarterly
onboardings in 2024/2025 and three in 2026. Three seeds are used. Donors are
trained only through the onboarding cutoff, with exact ordered input identities
binding cache reuse. Full-history holdout models remain fitted on 2022–2023;
they are not refitted after validation or H1.

Arms include local LightGBM/MLP, donor-pooled and FedAvg models with zero-shot
or fixed fine-tuning, proximal fine-tuning around frozen FedAvg weights,
five-round Ditto joining, a fixed local/FedAvg fine-tuned average, and the two
references. Zero-shot means no target weight updates, while its normalization
still uses the labeled target history. Adaptation settings are shared rules
chosen on 2024 rather than target-specific holdout tuning. A fixed 50/50
local/pooled fine-tuned average is a secondary descriptive control.

The frozen cold-start donor budgets are nine pooled epochs at learning rate
0.005 and nine FedAvg rounds of three local epochs at 0.01. Shared fine-tuning
uses three epochs at 0.01; the proximal strength is 0.01. Local MLP uses ten
epochs at 0.01, and local LightGBM selects 31 leaves/minimum child size 20.
These distinct realized donor budgets limit a causal federation-cost claim.
Experiments use CPU execution on an AMD Ryzen 9 3950X (16 cores/32 threads),
47.9 GiB physical RAM, Windows build 26200, Python 3.11.9, PyTorch 2.6.0+cu124
and LightGBM 4.6.0. Independent fits use up to 24 workers with one numerical
thread per worker. The CUDA-enabled library build does not imply GPU training.

## Metrics and analysis plan

nMAE is MAE divided by the corresponding training-cohort mean load. Cold-start
normalization uses the raw, legally available k-day target history. Seasonal
MASE uses a training/history-only 168-hour error scale, with the cold reference
also constrained to that history. Daily-peak MAE compares daily maxima on the
shared eligible hours, so an incomplete day is not a complete-day peak test; peak
timing error is the absolute elapsed-hour difference between the first actual
and predicted daily maxima. Undefined seasonal scales are reported as missing.

Seed metrics are averaged within authority. Cold-start ratios are then formed
within authority/onboarding before averaging across dates within authority.
We report BA medians, 10,000 BA-bootstrap resamples with seed 2026, and harm
shares. The paired quantities are local/pool fine-tuned transfer gain (TG),
FedAvg/pool fine-tuned error ratio (FC), FedAvg/best frozen personalized-arm
error ratio (PE), and local/frozen selected federated-arm net benefit (NFB).
The identity TG/FC×PE is not asserted when the selected arm is a hybrid.
Ratios of medians or reciprocals of already averaged ratios are not substitutes.

All choices and criteria were approved under the local plan SHA-256
`87cab68c5f8c804ee10f1538beb16a3909f8b948cb8cdafc2eeb0c1f053c7d23`
before H1 target access. This is a local workflow freeze, not an externally
timestamped public preregistration. The author explicitly approved using the
latest selected-arm CS.4 criterion as primary; the earlier fixed FedAvg
fine-tuned criterion is preserved as secondary. Four registered comparisons
use the specified practical thresholds and Holm adjustment. H2 repeats the
frozen analysis as temporal robustness, not a new selection stage. The
availability of historical public data limits what a local seal can establish.

The full-history personalized-FL criterion requires median Ditto/local-best
error ratio at most 0.98, upper CI below 1 and at most four BAs with any error
increase. At k=30 and k=90, the primary cold-start criterion requires median
NFB at least 1.05, lower CI above 1 and at most four BAs with gain ratio below
0.98. The federation-cost criterion requires median FC at most 1.03 and upper
CI below 1.05. One-sided paired Wilcoxon tests use log error ratios below zero
for full history, log gain ratios above zero for cold start, and log(FC/1.05)
below zero for the noninferiority comparison. Holm correction covers all four
tests at alpha=0.05; a confirmatory pass requires both adjusted significance
and all practical criteria. These hypothesis labels are distinct from the
year-based split labels. The original fixed-arm secondary rule requires
FedAvg-fine-tuned/local-LightGBM median error ratio at most 0.95, upper CI below
1 and at most four BAs with any error increase.

## Results

{{RESULT_TABLES}}

The full evidence report supplies every authority's error ratios, all seven
cells, quality-screened results, uncertainty intervals, original secondary
criteria, training budgets and coverage counts. Figures show the fixed
LightGBM timing ladder, cold-start gain/harm, pooled-hybrid control, paired
authority results, EIA quality screening and the timing contrasts. Validation
is descriptive after selection; no setting or
cohort is changed in response to the held-out results.

## Discussion and limitations

The results should be interpreted at the input condition and aggregation
level actually tested. Comparisons with the EIA reference do not establish
equal-information superiority. Timing effects compare separately tuned
pipelines on common rows; they are not randomized causal effects. An observed
weather advantage is an oracle difference, not a forecast-time benefit.
Single-point weather represents large service territories imperfectly, and
BA bootstrap does not eliminate spatial/economic dependence among authorities.
H2 covers only January–October and three onboarding dates, so cross-year changes
also reflect different seasonal coverage rather than temporal drift alone.

Cold-start gains can reflect sharing, fine-tuning or averaging. The pooled
hybrid control is essential when judging whether federation contributes a
distinct accuracy advantage. Realized donor optimization budgets differ,
so FC is descriptive rather than a controlled causal cost of federation.
Zero-shot results also require supervised target-history scaling. Neither
positive selected-arm results nor a negative federated result establish
universal behavior outside these model families, history lengths and years.

The implementation is an in-process simulation using public BA aggregates.
No formal privacy guarantee, secure aggregation, private utility deployment
or economic value is demonstrated. Model-byte accounting is computed payload
volume, not measured network communication; centralized raw-data accounting
is reported separately. We do not evaluate the unrelated original manuscript's
CNN/attention/GRU, PSO, pruning or SHAP experiments in this hourly study.

## Conclusion

This study provides an auditable comparison of operator-scale load forecasting
under explicit input timing and limited-history onboarding. The held-out
outcomes and practical criteria above constrain the claims: improved transfer
does not by itself establish a new algorithm or federation-specific advantage.
The accompanying scorer, source evidence, exact coverage indexes and frozen
analysis settings support review and reproduction of both favorable and
unfavorable findings.

## Data code and declarations

A local release candidate includes data, origins, normalization, baseline
predictions, standalone scoring, analysis tables, source terms and checksums.
Public DOI, final author/affiliation metadata, contributions, funding/conflicts,
target venue and maintenance contact are UNKNOWN pending author confirmation.
Public distribution also awaits author and repository-owner consent. The source
archive DOI above must not be presented as a DOI for this benchmark. The exact
access/completion receipts and source commit are retained with the candidate.
