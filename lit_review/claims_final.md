# Allowed claim sentences

These sentences describe the verified scope of the planned study. They do not
assert a positive effect, state-of-the-art performance, priority, or a completed
benchmark release. Outcome sentences must be filled from the approved sealed
evaluation, not inferred from validation selection.

## Abstract

“We evaluate how operator-forecast inputs, observed versus archived forecast
weather, and row-based versus timestamp-based lags change load-forecasting
comparisons across 20 U.S. balancing authorities.”

“Using leave-one-balancing-authority-out onboarding with 30, 90 and 365 days of
target history, we compare local learning, pooled transfer, federated transfer
and personalization under a common input and evaluation protocol.”

“We report paired per-BA error ratios and harm shares to distinguish transfer
gains, federation costs and personalization effects.”

## Introduction and positioning

“Building- and household-level transfer, cold-start forecasting and
personalization have established precedents, including BuildingsBench,
Taik and Cherkaoui, Moon et al., and Ristovska et al.; this study extends those
questions to the specified operator-scale onboarding and input-timing protocol.”

“Following system-load work on forecast-weather uncertainty by Fay and Ringwood,
we extend the observed-versus-forecast-weather comparison to a factorial BA-scale
evaluation that includes federated arms and operator-forecast inputs.”

“The contribution is an auditable empirical comparison under this protocol;
FedAvg, Ditto, few-shot transfer, and the general separation of federation and
personalization effects are not introduced here.”

## Claims withheld

- Any unconditional “first” or “novel decomposition” claim.
- The previous headline 25.3% improvement without its exact recomputed
  denominator, aggregation, comparator and input tier.
- “Federated learning preserves privacy” as a formal guarantee for this
  implementation. Parameter exchange alone does not provide that guarantee.
- Any claim of holdout generalization based on the 2024 selection experiments.
- A completed, citable benchmark release until standalone reproduction and the
  author-approved release steps are completed.

## Decision and search limits

The specified weather decision rule was triggered by the verified Fay and
Ringwood full text. The cold-start/decomposition framing was narrowed because
of verified building-level precedents. No verified full text in this bounded
review demonstrated the entire BA/utility onboarding plus archived-weather
availability protocol; this is a statement about the inspected sample, not an
absence theorem or priority claim.

Tang et al. (2023), DOI 10.1016/j.apenergy.2023.120860, is a required unresolved
seed. Metadata match the publisher, but detailed eligibility and protocol
features are UNKNOWN because its full text could not be obtained. It is kept
visible in the extraction table with `full_text_read=N` and is not used to claim
that a competing method lacks any feature.

OpenAlex supplied the retrievable search export. Semantic Scholar/arXiv API
requests were rate-limited; publisher/Scholar endpoints did not yield the
requested complete exports; institutional databases were unavailable. Counts
are logged as UNKNOWN where appropriate. Pending records are not counted as
exclusions. The evidence does not support calling this an exhaustive systematic
review.
