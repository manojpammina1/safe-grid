# Approved Paper B scoring

The author approved the exact preregistration in this chat on 2026-11-11.
`configs/freeze_b.json` records that approval. The approved file remains unchanged:

`87cab68c5f8c804ee10f1538beb16a3909f8b948cb8cdafc2eeb0c1f053c7d23`

This includes the explicit CS.4 amendment: the globally selected federated/hybrid
arm is primary for NFB; the original fixed FedAvg-fine-tuned/LightGBM criterion
remains a secondary result. Neither arm choices nor thresholds may change in
response to H1 or H2. H2 remains locked until a matching overall H1 completion
receipt exists. A full-history-only receipt cannot unlock H2.

## Model and input safeguards

`scripts.train_frozen_full_history` saves the 154 main and 22 coverage-sensitivity
models. It uses the original 2022-2023 fitting rows and 2024 checkpoint selection,
then requires every selected checkpoint and validation prediction to reproduce.
All 176 recovered models reproduced validation predictions exactly (0.0 MW maximum
difference). Their local model/receipt hashes are recorded in
`reports/holdout_preparation/model_recovery.json`.

Scoring uses `scripts.score_frozen_full_history`, which has no fitting or selection
operation. It checks the approved inputs/source hashes, recovered models and
common row identities. Normalization and MASE use the original registered training
rows. The legacy cell retains its historical model inputs but uses the canonical
timestamp seasonal comparator. The expanded primary cohort is reported separately.

`scripts.prepare_scoring_data` enforces approval before raw target access and
records that first access. It reconstructs all development calendar features
exactly before accepting the extended calendar. Weather uses the original real
station mappings and HRRR cycle/grid rules. The initial sandbox DNS failures were
preserved under `outputs/holdout/H1/network_failure_cache_20261111`; they are
transport failures, not evidence of missing archive observations. The fetch was
resumed with network access and an HTTP preflight check.

## Cold-start execution

`scripts.score_frozen_cold_start` retains the frozen validation adaptation
algorithm, with the approved settings supplied directly. Target histories use
the registered publication cutoff; all 19 donors exclude the target.
`scripts.analyze_holdout` uses the registered local/personalized/federated choices,
never reselects them, and reports the four-test Holm family and practical criteria.

The cache identity binds the exact ordered BA IDs, feature names and float arrays
passed to donor fitting. This changes cache bookkeeping only. The complete source
cohort hash is additionally recorded in the execution profile. January donor banks
can therefore be computed while H1 weather downloads, using development data only
for the 13 targets whose cutoffs precede the earliest H1 hour in any BA. The other
7 January targets must wait: their later time zones can legally use newly
published Eastern BA observations from H1. Reuse requires identical array hashes.

The full scoring pass, analyses and prediction verification must all finish before
the overall completion receipt is written. Existing `results/` remains immutable;
all scoring files belong under `outputs/holdout/`. No push or public release is
authorized by the preregistration approval.
