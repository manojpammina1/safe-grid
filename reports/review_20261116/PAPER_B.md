# Input timing and cold start transfer in day ahead balancing authority load forecasting

Sai Kalyani Rachapalli; Siddhartha Patnala; Manoj Pammina

Affiliations and corresponding author: UNKNOWN pending author confirmation.

## Abstract

Day-ahead load forecasting requires an explicit information cutoff. We audit
operator-forecast inputs, observed versus archived forecast weather, and lag
definitions across 20 U.S. balancing authorities. Seven input conditions compare
local and pooled LightGBM/MLPs, FedAvg and corrected Ditto. Selection uses 2024;
an approved local plan is frozen before 2025 evaluation and guarded 2026
robustness testing. Leave-one-authority-out onboarding uses 30, 90 and 365 days
of target history. The selected hybrid averages local LightGBM and fine-tuned
FedAvg forecasts. At 30 days in H1, the selected hybrid's local/model error ratio is 1.1208 (95% BA interval 1.0058–1.1507); 4 of 20 BAs are harmed under the registered gain-ratio threshold of 0.98. At 30 days in H2, the selected hybrid's local/model error ratio is 1.1409 (95% BA interval 1.0897–1.1592); 1 of 20 BAs are harmed under the registered gain-ratio threshold of 0.98. Full-history Ditto criteria fail in both years. 90-day cold start criteria fail in both years. A secondary local/pooled hybrid has similar median accuracy; its paired comparison intervals include one in both years, so federation-specific superiority is not established.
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

The comparison is an extension of established system-load and transfer work.
[Fay and Ringwood](https://doi.org/10.1109/TPWRS.2009.2038704) examined weather
forecast uncertainty in system-load prediction. More recently,
[Kaljevic et al.](https://arxiv.org/abs/2610.07232) compared absent, perfectly
known and synthetically uncertain future covariates on ISO/utility datasets,
including an operator demand-forecast input. Their perturbation experiment
differs from our use of issued HRRR forecasts with archived availability
evidence; future-covariate sensitivity itself is not a new question.

Operator-scale transfer and cold start also have direct precedents.
[Tzortzis et al.](https://doi.org/10.3390/math12010019) exclude a target country
from source pretraining and fine-tune a transferred MLP.
[Pendyala et al.](https://arxiv.org/abs/2609.06656) examine short target contexts
for utility/zone forecasting with a foundation model. Their daily forecast
horizons differ from our hourly day-ahead task; a 30-day forecast horizon must
not be confused with a 30-day training-history budget. General operator-scale
donor exclusion, fine-tuning and limited-history forecasting are established.

[Hertel et al.](https://arxiv.org/abs/2607.15705) release a benchmark across TSO,
feeder and customer levels with covariate ablations and public model predictions;
they explicitly acknowledge weather that may be unavailable at the forecast
time. [BuildingsBench](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf)
provides an earlier large-scale load-transfer benchmark. Benchmark release,
strong tree controls and per-series comparisons are not introduced here.

At household/building level,
[Widmer et al.](https://doi.org/10.1016/j.egyai.2023.100253),
[Briggs et al.](https://doi.org/10.1109/OAJPE.2022.3206220),
[Taik and Cherkaoui](https://doi.org/10.1109/ICC40277.2020.9148937),
[Barja-Martinez et al.](https://doi.org/10.1109/TIA.2024.3462668),
[Moon et al.](https://doi.org/10.3390/en13040886), and
[Ristovska et al.](https://doi.org/10.1016/j.egyai.2026.100815) establish transfer,
federation, personalization and unseen-client comparisons. General separation
of these effects is established; expressing them as ratios does not create a
new decomposition concept.

Relevant gray literature also constrains priority claims. The pinned
[surge-fm-v3 card](https://huggingface.co/Tylerbry1/surge-fm-v3/blob/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md)
discusses BA forecast-weather leakage, positional lags and duplicated rows.
[Chang's EIA-930 replication deposit](https://doi.org/10.5281/zenodo.24049915)
describes operator-comparator and demand-definition checks. We inspected these
primary artifacts, but did not independently reproduce their results or inspect
Chang's associated manuscript. No first-BA-audit claim is made.

The bounded review contains 38 inspected reports in 37 study families; 704
title-screened context records were not selected for full-text inclusion.
Tang et al. (10.1016/j.apenergy.2023.120860) remains access blocked and cannot
support an inference about missing competing features. The literature extension
was completed after holdout scoring and did not change models or hypotheses.
The supported contribution is the specific joint timing audit, archived forecast
evidence, controlled onboarding comparison and reproducible mixed findings.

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

Table 1. Common-cohort full-history primary cell. nMAE medians and 95% BA intervals; harm share is any higher error than local LightGBM.

| split | arm | median | ci_lower | ci_upper | harm_share_vs_local_lgbm |
| --- | --- | --- | --- | --- | --- |
| H1 | centralized | 0.049510 | 0.043179 | 0.055235 | 0.800000 |
| H1 | ditto | 0.046308 | 0.041909 | 0.052584 | 0.900000 |
| H1 | eia_df | 0.039722 | 0.027074 | 0.080516 | 0.400000 |
| H1 | fedavg | 0.060236 | 0.053575 | 0.069789 | 1.000000 |
| H1 | local | 0.046483 | 0.041306 | 0.053212 | 0.750000 |
| H1 | local_lgbm | 0.044153 | 0.040628 | 0.048785 | 0.000000 |
| H1 | pooled_lgbm | 0.045966 | 0.042552 | 0.049394 | 0.650000 |
| H1 | seasonal_naive | 0.098450 | 0.091208 | 0.118105 | 1.000000 |
| H2 | centralized | 0.058084 | 0.048763 | 0.067231 | 0.750000 |
| H2 | ditto | 0.056783 | 0.049561 | 0.067431 | 0.900000 |
| H2 | eia_df | 0.061576 | 0.032000 | 0.110189 | 0.450000 |
| H2 | fedavg | 0.069729 | 0.059480 | 0.083838 | 0.950000 |
| H2 | local | 0.056619 | 0.047249 | 0.064791 | 0.750000 |
| H2 | local_lgbm | 0.053182 | 0.048190 | 0.061959 | 0.000000 |
| H2 | pooled_lgbm | 0.050269 | 0.047508 | 0.060499 | 0.400000 |
| H2 | seasonal_naive | 0.110745 | 0.096365 | 0.141913 | 1.000000 |

Table 2. Frozen selected-arm cold-start net benefit, local error / federated-arm error. Harm share uses BA gain ratio <0.98.

| split | k | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| H1 | 30 | 1.120843 | 1.005843 | 1.150655 | 0.200000 |
| H1 | 90 | 1.026973 | 0.973619 | 1.062901 | 0.300000 |
| H1 | 365 | 1.015311 | 1.011540 | 1.022096 | 0.100000 |
| H2 | 30 | 1.140887 | 1.089724 | 1.159217 | 0.050000 |
| H2 | 90 | 0.987322 | 0.943584 | 1.037537 | 0.500000 |
| H2 | 365 | 1.034164 | 1.019950 | 1.049383 | 0.050000 |

Table 3. Registered hypotheses with Holm-adjusted p-values and practical criteria. H1 is primary; H2 repeats these fixed comparisons for robustness.

| split | hypothesis | median | ci_lower | ci_upper | p_holm | practical_pass | confirmatory_pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | H1 | 1.056372 | 1.034426 | 1.079073 | 0.999997 | False | False |
| H1 | H2@30 | 1.120843 | 1.005843 | 1.150655 | 0.038467 | True | True |
| H1 | H2@90 | 1.026973 | 0.973619 | 1.062901 | 0.701181 | False | False |
| H1 | H3 | 0.954596 | 0.919722 | 0.994156 | 0.095584 | True | False |
| H2 | H1 | 1.066782 | 1.037832 | 1.124805 | 1.000000 | False | False |
| H2 | H2@30 | 1.140887 | 1.089724 | 1.159217 | 0.000011 | True | True |
| H2 | H2@90 | 0.987322 | 0.943584 | 1.037537 | 1.000000 | False | False |
| H2 | H3 | 1.017260 | 0.979432 | 1.042493 | 0.032227 | True | True |

Table 4. Secondary federated-hybrid / pooled-hybrid error ratio. Harm share uses a ratio >1.02; this is descriptive.

| split | k | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| H1 | 30 | 1.003829 | 0.969022 | 1.032619 | 0.400000 |
| H1 | 90 | 0.947624 | 0.897688 | 1.006581 | 0.300000 |
| H1 | 365 | 1.001653 | 0.997739 | 1.007634 | 0.150000 |
| H2 | 30 | 1.005530 | 0.973580 | 1.026971 | 0.350000 |
| H2 | 90 | 1.051189 | 1.016219 | 1.071967 | 0.650000 |
| H2 | 365 | 0.991926 | 0.986602 | 0.999731 | 0.100000 |

Table 5. Original fixed FedAvg fine-tuned/local-LightGBM criterion, retained as secondary. Ratios above one indicate higher error than local training.

| split | k | median | ci_lower | ci_upper | any_error_harmed_BAs | v4_secondary_practical_pass |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | 30 | 1.055333 | 0.905437 | 1.217832 | 12 | False |
| H1 | 90 | 1.214964 | 1.084297 | 1.472618 | 18 | False |
| H2 | 30 | 0.932210 | 0.882415 | 0.961455 | 4 | True |
| H2 | 90 | 1.241561 | 1.151604 | 1.398066 | 20 | False |

![Figure 1. Input timing ladder for the fixed local LightGBM reference](../completed_b_20261111_v3/figures/leakage_ladder.png)

![Figure 2. Cold start net benefit and harm across target histories](../completed_b_20261111_v3/figures/cold_start_gain_and_harm.png)

![Figure 3. Fixed local and pooled hybrid control](../completed_b_20261111_v3/figures/fixed_pooled_hybrid_control.png)

![Figure 4. Paired authority outcomes with frozen choices](../completed_b_20261111_v3/figures/paired_ba_results.png)

![Figure 5. Later information operator forecast comparison](../completed_b_20261111_v3/figures/per_ba_ratio_vs_df.png)

![Figure 6. Paired input timing contrasts for local LightGBM](../completed_b_20261111_v3/figures/timing_effects.png)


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
The authors are Sai Kalyani Rachapalli (first and lead author), Siddhartha Patnala
and Manoj Pammina. This research was self-funded. Affiliations, corresponding
author, contributions, conflicts, final venue and maintenance contact remain
UNKNOWN pending confirmation. A public benchmark DOI is not yet reserved.
Public distribution also awaits author and repository-owner consent. The source
archive DOI above must not be presented as a DOI for this benchmark. The exact
access/completion receipts and source commit are retained with the candidate.

Author contacts: rsaikalyani@ieee.org; sid.patnala@ieee.org; manoj.pammina.jobs@gmail.com.

AI tools assisted software development, research organization, source review and drafting. The authors must verify and approve the final work and publisher-specific disclosure.

## References

- Widmer, Fabian; Nowak, Severin; Bowler, Benjamin; Huber, Patrick; Papaemmanouil, Antonios (2023). Data-driven comparison of federated learning and model personalization for electric load forecasting. Energy and AI. [https://doi.org/10.1016/j.egyai.2023.100253](https://doi.org/10.1016/j.egyai.2023.100253)

- Ristovska, Tamara; González-Vidal, Aurora; Skarmeta, Antonio F.; Kovatcheva, Eugenia; Gotsev, Lyubomir (2026). Federated Transfer Learning for cold-start building energy prediction under data scarcity and privacy constraints. Energy and AI. [https://doi.org/10.1016/j.egyai.2026.100815](https://doi.org/10.1016/j.egyai.2026.100815)

- Taik, Afaf; Cherkaoui, Soumaya (2020). Electrical Load Forecasting Using Edge Computing and Federated Learning. ICC 2020 - 2020 IEEE International Conference on Communications (ICC). [https://doi.org/10.1109/icc40277.2020.9148937](https://doi.org/10.1109/icc40277.2020.9148937)

- Fay, Damien; Ringwood, John V. (2010). On the Influence of Weather Forecast Errors in Short-Term Load Forecasting Models. IEEE Transactions on Power Systems. [https://doi.org/10.1109/tpwrs.2009.2038704](https://doi.org/10.1109/tpwrs.2009.2038704)

- Briggs, Christopher; Fan, Zhong; Andras, Peter (2022). Federated Learning for Short-Term Residential Load Forecasting. IEEE Open Access Journal of Power and Energy. [https://doi.org/10.1109/oajpe.2022.3206220](https://doi.org/10.1109/oajpe.2022.3206220)

- Emami, Patrick; Sahu, Abhijeet; Graf, Peter (2023). BuildingsBench: A Large-Scale Dataset of 900K Buildings and Benchmark for Short-Term Load Forecasting. Advances in Neural Information Processing Systems 36, Datasets and Benchmarks. [https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf)

- McMahan, Brendan; Moore, Eider; Ramage, Daniel; Hampson, Seth; Aguera y Arcas, Blaise (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. Proceedings of the 20th International Conference on Artificial Intelligence and Statistics. [https://proceedings.mlr.press/v54/mcmahan17a.html](https://proceedings.mlr.press/v54/mcmahan17a.html)

- Li, Tian; Hu, Shengyuan; Beirami, Ahmad; Smith, Virginia (2021). Ditto: Fair and Robust Federated Learning Through Personalization. Proceedings of the 38th International Conference on Machine Learning. [https://proceedings.mlr.press/v139/li21h.html](https://proceedings.mlr.press/v139/li21h.html)

- Barja-Martinez, Sara; Teng, Fei; Junyent-Ferré, Adrià; Aragüés-Peñalba, Mònica (2025). Personalized Federated Learning With Cost-Oriented Load Forecasting for Home Energy Management Systems. IEEE Transactions on Industry Applications. [https://doi.org/10.1109/tia.2024.3462668](https://doi.org/10.1109/tia.2024.3462668)

- Moon, Jihoon; Kim, Junhong; Kang, Pilsung; Hwang, Eenjun (2020). Solving the Cold-Start Problem in Short-Term Load Forecasting Using Tree-Based Methods. Energies. [https://doi.org/10.3390/en13040886](https://doi.org/10.3390/en13040886)

- Kaljevic, Tomas; Arzola, Ivan; Zhang, Yu (2026). Benchmarking Time Series Foundation Models for Load Forecasting Under Covariate Uncertainty. arXiv:2610.07232. [https://doi.org/10.48550/arXiv.2610.07232](https://doi.org/10.48550/arXiv.2610.07232)

- Hertel, Matthias; Pütz, Sebastian; Kolar, Jonathan; Schäfer, Benjamin; Mikut, Ralf; Hagenmeyer, Veit (2026). A Benchmark for Electrical Load Forecasting Across Grid Levels: Time-Series Transformers Outperform Established Methods. arXiv:2607.15705. [https://doi.org/10.48550/arXiv.2607.15705](https://doi.org/10.48550/arXiv.2607.15705)

- Pendyala, Varsha; Fu, Yiwei; Yan, Weizhong; Virani, Nurali (2026). Assessing Covariate-Informed Grid Load Forecasting with a Time-Series Foundation Model. 2026 International Joint Conference on Neural Networks (IJCNN). [https://doi.org/10.1109/ijcnn69854.2026.11728686](https://doi.org/10.1109/ijcnn69854.2026.11728686)

- Tzortzis, Alexandros Menelaos; Pelekis, Sotiris; Spiliotis, Evangelos; Karakolis, Evangelos; Mouzakitis, Spiros; Psarras, John; Askounis, Dimitris (2023). Transfer Learning for Day-Ahead Load Forecasting: A Case Study on European National Electricity Demand Time Series. Mathematics. [https://doi.org/10.3390/math12010019](https://doi.org/10.3390/math12010019)

- Tylerbry1 (2026). surge-fm-v3 model card. Hugging Face model card; not peer reviewed. [https://huggingface.co/Tylerbry1/surge-fm-v3/blob/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md](https://huggingface.co/Tylerbry1/surge-fm-v3/blob/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md)

- Chang, Liang-Cheng (2026). Replication package for Battery charging demand statistics and the evaluation of U.S. day-ahead load forecasts. Zenodo data set and software, version 1.2. [https://doi.org/10.5281/zenodo.24049915](https://doi.org/10.5281/zenodo.24049915)
