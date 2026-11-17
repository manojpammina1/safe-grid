# Supported contribution statements after the literature extension

Updated 2026-11-16 after the approved H1/H2 evaluations. This extension changes literature positioning only. The approved plan, models, cohort, predictions, thresholds and hypothesis outcomes remain unchanged.

## Abstract and introduction

“We quantify how operator-forecast inputs, observed versus archived forecast weather, and row-based versus timestamp-based lags change forecasting comparisons across 20 U.S. balancing authorities.”

“Using donor-excluded onboarding with 30, 90 and 365 days of target history, we compare local, pooled, federated, personalized and fixed hybrid approaches under the specified hourly forecast protocol.”

“We report paired per-authority error ratios, uncertainty intervals and harm shares, and supply data, predictions and standalone scoring for reproduction.”

## Extension of previous work

“System-level covariate uncertainty, operator-scale transfer and multi-grid forecasting benchmarks have direct precedents. We extend these questions through a joint operator-forecast/weather/lag audit, archived HRRR availability evidence and controlled BA onboarding comparisons.”

“Kaljevic et al. compare absent, perfect and synthetically uncertain future covariates; Hertel et al. provide a cross-grid benchmark; Pendyala et al. test short-context utility forecasting; and Tzortzis et al. exclude target countries from source pretraining. These general ideas are not introduced by SAFE-GRID.”

“The surge-fm-v3 model card directly precedes BA weather-timing and positional-lag auditing. Chang's EIA-930 replication deposit describes operator-comparator and demand-definition audits. Neither artifact's numerical results are independently reproduced here.”

“FedAvg, Ditto, few-shot transfer, averaging and separating transfer/federation/personalization effects are established. The contribution is the specific auditable protocol and empirical findings.”

## Outcome wording

“The selected 30-day hybrid satisfies the approved criteria in both evaluated years; the 90-day and full-history Ditto criteria fail. A fixed local/pooled hybrid has similar accuracy, leaving federation-specific superiority unestablished.”

H1 is the primary evaluation; H2 is the specified robustness repeat. Validation-selected findings are descriptive. The locally approved plan is not an externally timestamped public preregistration.

## Unsupported claims

- First BA audit, first operator cold start, first open load benchmark, novel general decomposition or a new optimizer.
- General state of the art, federation superiority or statistical equivalence from an interval merely including one.
- Matched-information superiority over potentially later-information EIA forecasts, or a causal federation effect with unequal realized budgets.
- Formal privacy, measured network savings, economic benefit or field deployment.
- A public benchmark DOI or final publication before a real deposit.

## Review boundary and access limitation

There are 38 fully inspected reports in 37 study families, including 34 energy reports and four methodological seeds. All 744 search-map records received title screening; 704 are context not selected for full-text inclusion, not full-text exclusions. Two primary external artifacts were inspected separately. This is not an exhaustive systematic review.

The required Tang seed (10.1016/j.apenergy.2023.120860) remains inaccessible: publisher HTTP403, OpenAlex closed, Semantic Scholar no open PDF. Its detailed protocol is UNKNOWN. It supports neither absence claims nor assertions that competitors lack a feature. Conservative extension wording removes dependence on an absence claim; it does not turn an inaccessible source into a completed reading.
