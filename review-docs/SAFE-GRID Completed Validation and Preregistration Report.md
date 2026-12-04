# SAFE-GRID completed development, validation and preregistration report

Generated 2026-11-11T15:00:19.616334+00:00. Canonical checkout: `C:\Users\manoj\Desktop\Freevidya\SAFE-GRID`. All results below are 2024 validation selection results, not sealed holdout evidence. No pushes were made. The 2025/2026 target values remain sealed. Federated experiments are single-host in-process simulations on public data, not utility deployments.

Disclosure: a unit-documentation search unexpectedly returned a public November-2026 U.S. aggregate-demand snippet outside the registered period/cohort. No registered BA holdout target value was obtained, and it was not used for selection/scoring. The pinned 2022 CSV header directly establishes MW units. [Exposure and unit-check receipt](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/unit_check_and_exposure_log.json>).

## Completion and interpretation

v5 Steps 1-3, the six-arm T0 gate and all eight approved station changes are complete. Literature verification, leakage/HRRR/cold-start code, all seven leakage cells and the full validation cold-start study are complete. Positive FL superiority is not assumed. Publication readiness still requires approved preregistration, sealed evaluation, outcome-aligned manuscript revision and the later release/reproduction steps.

## Local commits and changed files

- **ee678dba4d91e91688b58dac0ab287b83338d7a7 Archive the daily replication source on its paper branch**

  Changed: `legacy/v1_code/publication/PROTOCOL.md`, `legacy/v1_code/publication/evaluate.py`, `legacy/v1_code/publication/experiment.py`, `legacy/v1_code/publication/explain_sensitivity.py`, `legacy/v1_code/publication/test_protocol.py`.

- **018cfd68fab0adb734b0541539c2014217c508ac Preserve pilot CLI and commercial pilot assets on their own branch**

  Changed: `commercial/ARCHITECTURE.md`, `commercial/IMPLEMENTATION_PLAN.md`, `commercial/README.md`, `commercial/configs/pilot_default.yaml`, `commercial/docker/README.md`, `commercial/fixtures/synthetic_pilot_day.csv`, `commercial/guardrails/CLAIM_LEDGER.md`, `commercial/guardrails/LANGUAGE.md`, `commercial/guardrails/PILOT_DATA_POLICY.md`, `commercial/guardrails/PUBLIC_DATA_POLICY.md`, `commercial/guardrails/ROI_WORDING.md`, `commercial/ops/LEGAL_CHECKLIST.md`, `commercial/ops/PILOT_PLAYBOOK.md`, `commercial/phases/PHASE0_CHECKLIST.md`, `commercial/website/README.md`, `pyproject.toml`, `safegrid/cli.py`, `safegrid/pilot/__init__.py`, `safegrid/pilot/audit.py`, `safegrid/pilot/baseline.py`, `safegrid/pilot/commands.py`, `safegrid/pilot/metrics.py`, `safegrid/pilot/schema.py`, `safegrid/pilot/validate.py`, `tests/test_pilot.py`.

- **d7a4f5b848242cf78e00f188ea17b1d5d2d42fb6 Normalize repository text to LF**

  Changed: `.gitattributes`, `safegrid/federated/compression_runner.py`.

- **ce5daeba1b477c0e2b91833cf50021deb458ca55 Upload the global Ditto copy and retain local personalization**

  Changed: `safegrid/federated/flower_client.py`, `tests/test_fl_smoke.py`.

- **0c463aa4c6fbee18e5a6f29c5e5e9b6238be3577 Tune each neural arm on median per-BA validation nMAE**

  Changed: `safegrid/evaluation/metrics.py`, `safegrid/federated/metrics_fl.py`, `safegrid/federated/partitions.py`, `safegrid/federated/runner.py`, `scripts/tune_fl_hparams.py`, `tests/test_fl_tuning.py`.

- **9dde983e698e93145f510dd04f4108bf45bdc43b Join NOAA and EIA weather by verified UTC instants**

  Changed: `safegrid/data/builder.py`, `safegrid/data/eia930_bulk.py`, `safegrid/data/noaa.py`, `tests/data/dst_sources.md`, `tests/data/eia930_2024_dst.csv`, `tests/data/lcd_2024_dst.csv`, `tests/test_eia930_bulk.py`, `tests/test_noaa.py`.

- **07b96adccb0f95311e9e46095df9f9dc3c4fb1b4 Gate proposed stations and reject synthetic weather**

  Changed: `configs/data/eia930_featured.yaml`, `configs/data/eia930_featured_smoke.yaml`, `docs/DATASET_CARD_eia930_v1.md`, `safegrid/data/builder.py`, `safegrid/data/noaa.py`, `tests/test_noaa.py`.

- **2b4476994df0d1a4bf4aeebd9d29ea29536af2d8 Build the sealed Paper B UTC protocol and match neural budgets**

  Changed: `configs/data/eia930_v5.yaml`, `configs/experiments/eia930_v5_gate.yaml`, `configs/forecast_task.yaml`, `docs/PAPER_B_PROTOCOL.md`, `safegrid/config/forecast_task.py`, `safegrid/data/builder.py`, `safegrid/data/eia930_bulk.py`, `safegrid/data/eia930_v5.py`, `safegrid/data/holdout.py`, `safegrid/federated/loop.py`, `safegrid/federated/partitions.py`, `safegrid/federated/runner.py`, `safegrid/federated/validation.py`, `safegrid/models/fed_residual_mlp.py`, `scripts/tune_fl_hparams.py`, `tests/test_fl_tuning.py`, `tests/test_forecast_task.py`, `tests/test_paper_b_protocol.py`.

- **45d3f5772164bb99be4ce0ee1d6b0e8b9775d7f7 Run the six-arm T0 gate on 2024 validation**

  Changed: `scripts/run_validation_gate.py`.

- **841c815206698b72cafa28bd45b865b6eca21bdb Enable the approved stations and verify development weather coverage**

  Changed: `configs/data/eia930_featured.yaml`, `configs/data/eia930_featured_smoke.yaml`, `configs/data/eia930_v5.yaml`, `docs/DATASET_CARD_eia930_v1.md`, `safegrid/data/noaa.py`, `scripts/rebuild_observed_weather.py`, `tests/data/dst_sources.md`, `tests/data/isd_tampa_2024.txt`, `tests/test_noaa.py`.

- **5ff07db67cce3faed93411a17d9e0416d01c67f0 Add guarded leakage tiers and common-row validation predictions**

  Changed: `configs/tiers/dfin_wfcst.yaml`, `configs/tiers/dfin_wnone.yaml`, `configs/tiers/dfin_wobs.yaml`, `configs/tiers/dfout_wfcst.yaml`, `configs/tiers/dfout_wnone.yaml`, `configs/tiers/dfout_wobs.yaml`, `configs/tiers/legacy_rowshift.yaml`, `safegrid/config/forecast_task.py`, `safegrid/data/leakage.py`, `safegrid/evaluation/leakage.py`, `safegrid/features/lags.py`, `safegrid/federated/factorial.py`, `safegrid/federated/partitions.py`, `safegrid/federated/validation.py`, `safegrid/models/lightgbm_model.py`, `scripts/run_leakage_audit.py`, `tests/test_tiers.py`.

- **e330f819ed256ceb6d8324498181c8b47ac83be1 Verify novelty literature and narrow manuscript claims**

  Changed: `.gitignore`, `lit_review/README.md`, `lit_review/claims_final.md`, `lit_review/export_review.py`, `lit_review/extraction.csv`, `lit_review/novelty_matrix.md`, `lit_review/query_log.csv`, `lit_review/reading_notes.json`, `lit_review/references_verification.csv`, `lit_review/review_protocol.md`, `lit_review/screening_counts.json`, `lit_review/screening_log.csv`, `lit_review/search_flow.json`, `lit_review/source_metadata.json`, `paper/references.bib`, `pyproject.toml`.

- **7bd529ab695adc8256125f63995176f69721582f Build and verify forecast-time-valid HRRR weather pipeline**

  Changed: `docs/DATASET_CARD_hrrr.md`, `pyproject.toml`, `safegrid/data/hrrr.py`, `scripts/audit_hrrr_availability.py`, `scripts/fetch_hrrr.py`, `tests/test_hrrr_validity.py`.

- **62a2912438b946ef40ab8b2d949dbd2ab469c6e2 Implement publication-aware cold-start validation and gate**

  Changed: `configs/cold_start.yaml`, `docs/COLD_START_VALIDATION.md`, `safegrid/evaluation/cluster_stats.py`, `safegrid/evaluation/leakage.py`, `safegrid/federated/cold_start.py`, `safegrid/federated/loop.py`, `safegrid/training/resources.py`, `scripts/analyze_cold_start.py`, `scripts/run_cold_start.py`, `scripts/run_leakage_audit.py`, `tests/test_cold_start.py`, `tests/test_cpu_resources.py`, `tests/test_tiers.py`, `tests/test_week8_models.py`.

- **b9524b75865f875c19ff324a69ddeaf34d8c18be Complete seven-cell leakage and cold-start validation**

  Changed: `.gitattributes`, `.gitignore`, `docs/COLD_START_VALIDATION.md`, `docs/LEAKAGE_VALIDATION.md`, `docs/PAPER_B_PROTOCOL.md`, `figures/decomposition_bars.pdf`, `figures/decomposition_bars.png`, `figures/harm_share.pdf`, `figures/harm_share.png`, `figures/leakage_waterfall.pdf`, `figures/leakage_waterfall.png`, `figures/per_ba_ratio_vs_df.pdf`, `figures/per_ba_ratio_vs_df.png`, `figures/ratio_vs_k.pdf`, `figures/ratio_vs_k.png`, `reports/validation_b/README.md`, `reports/validation_b/SOURCE_MANIFEST.json`, `reports/validation_b/cold_start/bytes.csv`, `reports/validation_b/cold_start/characteristics_protocol.json`, `reports/validation_b/cold_start/decomposition.csv`, `reports/validation_b/cold_start/descriptive_associations.csv`, `reports/validation_b/cold_start/donor_budgets.csv`, `reports/validation_b/cold_start/frozen_choices.json`, `reports/validation_b/cold_start/hybrid_control_per_ba.csv`, `reports/validation_b/cold_start/hybrid_control_per_fold.csv`, `reports/validation_b/cold_start/hybrid_control_protocol.json`, `reports/validation_b/cold_start/hybrid_control_summary.csv`, `reports/validation_b/cold_start/per_ba.csv`, `reports/validation_b/cold_start/per_ba_characteristics.csv`, `reports/validation_b/cold_start/per_ba_ratios.csv`, `reports/validation_b/cold_start/selected_settings.json`, `reports/validation_b/cold_start/v4_original_secondary.csv`, `reports/validation_b/cold_start_gate_per_ba.csv`, `reports/validation_b/cold_start_gate_summary.json`, `reports/validation_b/environment.json`, `reports/validation_b/hrrr_availability.json`, `reports/validation_b/hrrr_coverage.json`, `reports/validation_b/hrrr_spot_checks.json`, `reports/validation_b/leakage/analysis_protocol.json`, `reports/validation_b/leakage/claim_inflation.csv`, `reports/validation_b/leakage/common_cohort_coverage.csv`, `reports/validation_b/leakage/compute_summary.json`, `reports/validation_b/leakage/df_quality_counts.csv`, `reports/validation_b/leakage/effects.csv`, `reports/validation_b/leakage/frozen_settings.json`, `reports/validation_b/leakage/leakage_ladder.csv`, `reports/validation_b/leakage/per_ba.csv`, `reports/validation_b/leakage/per_ba_seed.csv`, `reports/validation_b/leakage/selection_budgets.csv`, `reports/validation_b/leakage/training_budgets.csv`, `reports/validation_b/prediction_verification.json`, `reports/validation_b/primary_coverage/cohort/manifest.json`, `reports/validation_b/primary_coverage/cohort_coverage.csv`, `reports/validation_b/primary_coverage/cohort_drop_reasons.csv`, `reports/validation_b/primary_coverage/compute_summary.json`, `reports/validation_b/primary_coverage/per_ba.csv`, `reports/validation_b/primary_coverage/per_ba_seed.csv`, `reports/validation_b/primary_coverage/sensitivity_design.json`, `reports/validation_b/primary_coverage/summary.csv`, `reports/validation_b/pytest.txt`, `reports/validation_b/results_integrity.json`, `reports/validation_b/timestamp_coverage.json`, `reports/validation_b/unit_check_and_exposure_log.json`, `reports/validation_b/v5_gate.json`, `reports/validation_b/weather_coverage.json`, `safegrid/config/leakage_protocol.py`, `safegrid/evaluation/df_quality.py`, `scripts/analyze_cold_start.py`, `scripts/analyze_hybrid_control.py`, `scripts/analyze_leakage.py`, `scripts/analyze_primary_coverage.py`, `scripts/export_validation_tables.py`, `scripts/finalize_leakage_references.py`, `scripts/plot_novelty_validation.py`, `scripts/reuse_leakage_predictions.py`, `scripts/run_cold_start.py`, `scripts/run_leakage_audit.py`, `scripts/verify_validation_outputs.py`, `scripts/write_validation_report.py`, `tests/test_df_quality.py`.

- **99f237029f5ef576beb024efc5597b1928e94b91 Draft frozen Paper B preregistration for author approval**

  Changed: `configs/prereg_b.yaml`, `configs/prereg_b.yaml.sha256`, `reports/validation_b/README.md`, `reports/validation_b/prereg_b_source_snapshot.zip`, `scripts/draft_prereg_b.py`.

## Tests and integrity

The complete isolated suite passed **140 tests**, with **0 failures** and two existing NumPy horizon warnings. The final targeted cold-start/tier/resource checks passed 23 tests. Earlier failures included an incomplete synthetic projection fixture and optional-library test mocking; both were fixed. Initial parallel fits also hit Windows commit-memory limits; completed fits were retained and unfinished jobs resumed. These failures are not counted as poor model scores.

[Full test log](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/pytest.txt>) · [Results integrity receipt](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/results_integrity.json>)

All **34** existing `results/` files match the pre-work ZIP by SHA-256; changed/removed/added files: 0/0/0. No files were deleted.

Backup: `C:/Users/manoj/Desktop/Freevidya/SAFE-GRID-backup-20261109-230729.zip`, 364343 entries, SHA-256 `de52fa6c9ff6ab98e5ae2a8e785703119cbd111a2c98c24540210538822bafe0`.

| File | SHA-256 | Manifest |
|---|---|---|
| experiment.py | cafbc152a80446a8e1152e31a67b58565f5850efc83fce23ae4c24a784d5642c | MATCH |
| PROTOCOL.md | 0673f69d9cceee51e14690892adffddc9b0b5a71273a0cc92561f211c17a90bb | MATCH |
| evaluate.py | 40bbd910b80205daecc2c2268c9e6650acc8eec83945d1fdeb87a6afa31d6245 | MATCH |
| explain_sensitivity.py | 2d6b9dd78456617a9cf7e6ad9f4e45d17278acfcf61cc877725ae89873f13b0c | UNKNOWN: no manifest entry |
| test_protocol.py | b21bf9232ff0f251c375faeb56f66cdb687178c15a6f1931198c637e47e5acac | UNKNOWN: no manifest entry |

## Data, stations and coverage

The development calendar has 522720 rows across 20 BAs: 347040 train and 175680 validation rows. Missing/nonpositive targets are retained as NaN (771 train, 247 validation). The seven-cell common cohort has 339826 train and 174403 validation rows. It excludes 8491 calendar rows, including 6791 additional rows after target/seasonal-reference eligibility. No BA is excluded.

| BA | train missing % | val missing % | H1 missing % | H2 missing % | Weather raw missing % | After <=3h forward fill % |
|---|---|---|---|---|---|---|
| AZPS | 0.000 | 0.000 | 0.000 | 0.000 | 0.585 | 0.432 |
| BPAT | 0.000 | 0.000 | 0.000 | 0.000 | 0.696 | 0.429 |
| CISO | 0.000 | 0.000 | 0.000 | 0.000 | 1.083 | 0.723 |
| CPLE | 0.000 | 0.000 | 0.000 | 0.000 | 0.287 | 0.176 |
| DUK | 0.000 | 0.000 | 0.000 | 0.000 | 1.515 | 0.911 |
| ERCO | 0.000 | 0.000 | 0.000 | 0.000 | 0.612 | 0.471 |
| FPC | 0.000 | 0.000 | 0.000 | 0.000 | 0.360 | 0.268 |
| FPL | 0.000 | 0.000 | 0.000 | 0.000 | 0.360 | 0.241 |
| ISNE | 0.000 | 0.000 | 0.000 | 0.000 | 0.356 | 0.153 |
| LGEE | 0.000 | 0.000 | 0.000 | 0.000 | 0.666 | 0.279 |
| MISO | 0.000 | 0.000 | 0.000 | 0.000 | 0.578 | 0.444 |
| NEVP | 0.000 | 0.000 | 0.000 | 0.000 | 1.840 | 1.094 |
| NYIS | 0.000 | 0.000 | 0.000 | 0.000 | 0.731 | 0.348 |
| PACE | 0.000 | 0.000 | 0.000 | 0.000 | 0.524 | 0.402 |
| PJM | 0.000 | 0.000 | 0.000 | 0.000 | 0.333 | 0.119 |
| PSCO | 0.000 | 0.000 | 0.000 | 0.000 | 0.566 | 0.390 |
| SOCO | 0.000 | 0.000 | 0.000 | 0.000 | 0.233 | 0.092 |
| SRP | 0.000 | 0.000 | 0.000 | 0.000 | 0.585 | 0.432 |
| SWPP | 0.000 | 0.000 | 0.000 | 0.000 | 0.918 | 0.715 |
| TVA | 0.000 | 0.000 | 0.000 | 0.000 | 0.712 | 0.463 |

H1/H2 percentages concern timestamp coverage only. Demand-value completeness is UNKNOWN because those columns were not read. Train: 2022-01-08 through 2023-12-31; validation: 2024; H1: 2025; H2: 2026-01 through 2026-10.

Common-mask unusable percentages below include additional feature/legacy/comparator requirements, unlike timestamp missingness. SRP and FPL have substantial training losses; the extra primary-eligibility experiment below checks sensitivity. CS retains the main matched cohort.

| ba_id | train | val |
|---|---|---|
| AZPS | 0.559 | 0.228 |
| BPAT | 0.467 | 0.353 |
| CISO | 0.461 | 2.732 |
| CPLE | 0.530 | 0.000 |
| DUK | 0.813 | 1.104 |
| ERCO | 0.663 | 0.091 |
| FPC | 0.202 | 0.410 |
| FPL | 6.264 | 1.969 |
| ISNE | 0.207 | 0.046 |
| LGEE | 0.288 | 0.262 |
| MISO | 0.703 | 0.820 |
| NEVP | 0.496 | 2.277 |
| NYIS | 0.317 | 0.478 |
| PACE | 0.536 | 0.137 |
| PJM | 0.715 | 1.127 |
| PSCO | 0.945 | 0.091 |
| SOCO | 0.150 | 0.011 |
| SRP | 25.617 | 1.856 |
| SWPP | 0.813 | 0.546 |
| TVA | 0.830 | 0.000 |

Enabled changes: BPAT Portland WBAN 24229; CPLE Raleigh-Durham 13722; LGEE Louisville 93821; NEVP Las Vegas 23169; PSCO Denver 03017; SRP Phoenix 23183; PACE Salt Lake City 24127; DUK Charlotte 13881. PACE is GHCN USW00024127 / ISD 72572024127. [NCEI station inventory](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv) · [Salt Lake City station](https://www.ncei.noaa.gov/cdo-web/datasets/GHCND/stations/GHCND%3AUSW00024127/detail). No seasonal proxy is used. FPC uses real observations from the same airport when LCD is incomplete.

## Earlier six-arm T0 gate

This historical one-seed gate normalizes by mean validation load, whereas the novelty tables normalize by mean training load. Do not directly compare their numeric nMAEs. Both federated arms failed its 3% improvement screen.

| BA | seasonal_naive | lightgbm | local | centralized | fedavg | ditto |
|---|---|---|---|---|---|---|
| AZPS | 9.288 | 4.758 | 4.869 | 5.743 | 6.322 | 4.864 |
| BPAT | 7.134 | 3.325 | 3.344 | 3.694 | 4.350 | 3.338 |
| CISO | 7.319 | 3.444 | 3.681 | 4.216 | 4.398 | 3.631 |
| CPLE | 14.393 | 7.923 | 8.011 | 8.178 | 8.118 | 8.263 |
| DUK | 11.572 | 6.183 | 6.332 | 6.497 | 6.495 | 6.510 |
| ERCO | 8.464 | 4.360 | 4.451 | 4.869 | 5.287 | 4.548 |
| FPC | 10.497 | 5.990 | 6.281 | 6.740 | 7.044 | 6.685 |
| FPL | 8.382 | 4.581 | 4.816 | 5.263 | 5.686 | 4.888 |
| ISNE | 10.612 | 6.227 | 6.319 | 6.382 | 6.409 | 6.399 |
| LGEE | 12.950 | 7.014 | 7.097 | 7.183 | 6.983 | 7.022 |
| MISO | 7.453 | 3.337 | 3.369 | 3.650 | 3.907 | 3.517 |
| NEVP | 9.118 | 4.029 | 4.239 | 5.131 | 5.782 | 4.332 |
| NYIS | 8.867 | 4.734 | 4.699 | 4.812 | 4.955 | 4.684 |
| PACE | 6.011 | 3.491 | 3.846 | 3.613 | 3.409 | 4.400 |
| PJM | 9.559 | 4.460 | 4.479 | 4.668 | 4.785 | 4.439 |
| PSCO | 8.852 | 5.919 | 5.888 | 6.314 | 5.762 | 5.782 |
| SOCO | 10.338 | 5.323 | 5.332 | 5.496 | 5.709 | 5.238 |
| SRP | 8.995 | 4.636 | 5.864 | 8.784 | 8.502 | 6.947 |
| SWPP | 8.491 | 4.047 | 6.022 | 14.987 | 20.259 | 9.494 |
| TVA | 22.786 | 11.367 | 16.087 | 13.311 | 16.792 | 15.415 |

| Arm | Median nMAE % | Harm share % |
|---|---|---|
| seasonal_naive | 9.056 | 100.000 |
| lightgbm | 4.685 | 0.000 |
| local | 5.100 | 90.000 |
| centralized | 5.619 | 100.000 |
| fedavg | 5.772 | 85.000 |
| ditto | 5.063 | 80.000 |

[Gate metrics and detailed training budgets](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/v5_gate.json>)

## Literature evidence and claim scope

The search window is 2017-2026, with mandatory methodological seeds and the documented Fay (2010) backward-search timing exception.

53 queries/attempts are logged with dates and known counts. OpenAlex returned 774 records, 735 unique IDs; version merging and explicit/backward additions yielded 744 screening records. There are 34 included inspected reports (30 energy and four methodological reports), representing 33 study families; one inspected report was excluded. Another 281 records await manual screening, 427 were not prioritized by title triage, and one required seed awaits full text. All 43 bibliography entries have verified primary-source metadata. This is a bounded review, not an exhaustive systematic review. Missing database counts are UNKNOWN, never fabricated.

[Search log](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/query_log.csv>) · [Screening log](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/screening_log.csv>) · [Full-text extraction](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/extraction.csv>) · [Ten closest papers and overlap evidence](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/novelty_matrix.md>)

- [Ristovska et al. 2026](https://doi.org/10.1016/j.egyai.2026.100815): Building cold start and federation/personalization decomposition already exist.

- [BuildingsBench 2023](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf): Large load-transfer benchmark with strong LightGBM controls.

- [Fay and Ringwood 2010](https://doi.org/10.1109/TPWRS.2009.2038704): System-load effects of forecast-weather error precede this audit.

- [Widmer et al. 2023](https://doi.org/10.1016/j.egyai.2023.100253): Local, central, federated and personalized paired comparisons precede this study.

- [Taik and Cherkaoui 2020](https://doi.org/10.1109/ICC40277.2020.9148937): Excluded-household evaluation and local fine-tuning are established.

- [Briggs et al. 2022](https://doi.org/10.1109/OAJPE.2022.3206220): FL/clustering pretraining and personalization controls are established.

- [Barja-Martinez et al. 2025](https://doi.org/10.1109/TIA.2024.3462668): Limited-history local/global/personalized comparisons are established.

- [Bose et al. 2024](https://arxiv.org/abs/2404.01517): Personalized shared layers and communication savings precede this study.

- [Moon et al. 2020](https://doi.org/10.3390/en13040886): Donor-excluded cold-start transfer with tree models is established.

- [Hooshmand and Sharma 2019](https://doi.org/10.1145/3307772.3328284): Pretraining, zero shot, fine-tuning and target scaling are established.

Proposed scope: evaluate operator-forecast inputs, observed versus archived forecast weather and lag construction across 20 BAs; compare leave-one-BA-out onboarding under 30/90/365-day histories; report paired operator ratios and harm shares. These are empirical extensions, not new FL algorithms or a new general decomposition. [Exact permitted claim sentences](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/claims_final.md>). Tang et al. 2023 (10.1016/j.apenergy.2023.120860) remains UNKNOWN at protocol level because its full text was inaccessible; it supports no absence/priority claim.

## HRRR evidence

Verified bucket `noaa-hrrr-bdp-pds`, path `hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2`, `.idx`-bounded 2 m temperature messages. Nearest grid cells use the approved station coordinates. [NOAA registry entry](https://registry.opendata.aws/noaa-hrrr-pds/) · [Dataset card](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/docs/DATASET_CARD_hrrr.md>).

| cycle | n | median_h | p99_h | max_h |
|---|---|---|---|---|
| 6 | 204 | 1.3478 | 1.7083 | 3.0169 |
| 12 | 204 | 1.3518 | 3.2776 | 3.7836 |

The sample contains 408 file headers across 2024-2026 (204 for each cycle), with zero late 12Z files at any BA cutoff. Archive LastModified is a conservative availability proxy, not a historical ingestion SLA. Development extraction completed 1089 source days, 522720 rows and 20 BAs: no duplicate BA/target keys, late issue times or late file timestamps. Every BA has exactly one earlier-06Z fallback (source 2022-08-11, target August 12), 24 fallback hours and zero missing origins. No BA exceeds the 2% threshold. The 12Z objects were replaced later and conservatively rejected.

All ten randomly selected station values matched a full GRIB decode exactly (0.0 F difference, 0.1 F tolerance). Logged successful range-message bytes total 36444889708; this excludes additional retry/restart traffic. The final UTC weather timestamps reach January 1, 2025 only to cover local December 31, 2024; no 2025 demand targets were read.

## Leakage cells: validation only

nMAE values below are percentages of mean training load. Neural rows first average five seeds within BA; tree arms have one seed. DF-in and observed weather are availability-oracle diagnostics. EIA is a late-available reference, not an origin-available input in the primary cell.

| cell | centralized | ditto | fedavg | local | local_lgbm | pooled_lgbm |
|---|---|---|---|---|---|---|
| dfin_wobs | 3.380 | 2.943 | 3.564 | 2.888 | 2.905 | 2.936 |
| dfin_wfcst | 3.512 | 3.069 | 3.686 | 2.962 | 3.049 | 3.035 |
| dfin_wnone | 3.512 | 3.145 | 3.615 | 3.018 | 3.093 | 3.109 |
| dfout_wobs | 4.326 | 3.914 | 5.584 | 3.898 | 3.615 | 3.774 |
| dfout_wfcst | 4.463 | 4.275 | 5.808 | 4.279 | 3.945 | 4.165 |
| dfout_wnone | 5.770 | 5.288 | 6.022 | 5.300 | 4.921 | 4.907 |
| legacy_rowshift | 3.397 | 2.888 | 3.570 | 2.702 | 2.872 | 2.896 |

Harm below means any higher BA nMAE than local LightGBM (percent of BAs). The separate >2% harm definition is also retained in the CSV.

| cell | centralized | ditto | fedavg | local | local_lgbm | pooled_lgbm |
|---|---|---|---|---|---|---|
| dfin_wobs | 95 | 80 | 95 | 45 | 0 | 90 |
| dfin_wfcst | 80 | 60 | 90 | 35 | 0 | 70 |
| dfin_wnone | 75 | 70 | 85 | 20 | 0 | 65 |
| dfout_wobs | 95 | 95 | 100 | 80 | 0 | 90 |
| dfout_wfcst | 95 | 95 | 100 | 80 | 0 | 80 |
| dfout_wnone | 95 | 90 | 90 | 85 | 0 | 75 |
| legacy_rowshift | 95 | 80 | 95 | 35 | 0 | 90 |

Primary-cell per-BA nMAE (%):

| ba_id | centralized | ditto | eia_df | fedavg | local | local_lgbm | pooled_lgbm | seasonal_naive |
|---|---|---|---|---|---|---|---|---|
| AZPS | 5.371 | 5.324 | 4.382 | 7.014 | 4.515 | 4.571 | 4.555 | 10.153 |
| BPAT | 3.401 | 2.659 | 2.039 | 5.566 | 2.576 | 2.603 | 2.721 | 7.248 |
| CISO | 3.946 | 3.661 | 6.922 | 6.025 | 3.614 | 3.400 | 3.677 | 7.450 |
| CPLE | 5.509 | 4.745 | 3.961 | 6.096 | 4.682 | 4.485 | 5.163 | 14.523 |
| DUK | 4.427 | 4.156 | 2.946 | 5.121 | 4.113 | 3.928 | 4.288 | 11.732 |
| ERCO | 4.320 | 5.134 | 2.273 | 5.490 | 4.617 | 4.665 | 4.488 | 8.915 |
| FPC | 5.099 | 4.932 | 23.903 | 6.925 | 4.806 | 4.566 | 4.798 | 10.491 |
| FPL | 4.498 | 4.233 | 3.445 | 6.866 | 4.254 | 3.963 | 4.224 | 8.493 |
| ISNE | 5.325 | 5.124 | 2.575 | 5.962 | 5.132 | 4.837 | 5.115 | 10.582 |
| LGEE | 5.124 | 4.317 | 7.993 | 5.761 | 4.303 | 4.373 | 4.459 | 13.216 |
| MISO | 2.914 | 2.525 | 2.749 | 3.184 | 2.585 | 2.426 | 2.609 | 7.407 |
| NEVP | 4.377 | 3.664 | 7.556 | 5.855 | 3.623 | 3.446 | 3.646 | 9.548 |
| NYIS | 3.992 | 3.708 | 3.316 | 4.410 | 3.684 | 3.514 | 3.706 | 8.865 |
| PACE | 3.199 | 3.470 | 4.318 | 3.758 | 3.216 | 2.991 | 2.903 | 6.236 |
| PJM | 3.764 | 3.626 | 3.632 | 4.420 | 3.589 | 3.543 | 3.743 | 9.754 |
| PSCO | 5.280 | 4.804 | 6.272 | 5.282 | 4.985 | 4.684 | 4.753 | 9.066 |
| SOCO | 3.879 | 3.552 | 1.781 | 4.550 | 3.581 | 3.420 | 3.991 | 10.497 |
| SRP | 10.542 | 5.547 | 3.518 | 12.742 | 5.425 | 4.284 | 4.105 | 9.822 |
| SWPP | 28.454 | 7.127 | 2.401 | 46.876 | 4.881 | 3.309 | 3.476 | 8.698 |
| TVA | 12.629 | 11.649 | 8.375 | 12.860 | 11.884 | 9.663 | 10.364 | 24.628 |

### Paired effects

Each ratio is numerator/denominator within BA; intervals are 10000 paired BA bootstrap resamples. Ratios below one mean the numerator has lower error.

| BA | effect | arm | median | ci_lower | ci_upper |
|---|---|---|---|---|---|
| 0 | DF_wobs | local_lgbm | 0.7634 | 0.6947 | 0.8787 |
| 1 | DF_wfcst | local_lgbm | 0.7471 | 0.7076 | 0.8655 |
| 2 | DF_wnone | local_lgbm | 0.6067 | 0.4887 | 0.7193 |
| 3 | weather_oracle_dfin | local_lgbm | 0.9745 | 0.9289 | 0.9855 |
| 4 | weather_oracle_dfout | local_lgbm | 0.9701 | 0.9162 | 0.9874 |
| 5 | weather_value_dfin | local_lgbm | 0.9842 | 0.9496 | 1.0087 |
| 6 | weather_value_dfout | local_lgbm | 0.7848 | 0.7576 | 0.8257 |
| 7 | lag | local_lgbm | 0.9969 | 0.9929 | 1.0006 |
| 16 | DF_wobs | pooled_lgbm | 0.7416 | 0.6854 | 0.8521 |
| 17 | DF_wfcst | pooled_lgbm | 0.7302 | 0.6773 | 0.8282 |
| 18 | DF_wnone | pooled_lgbm | 0.5951 | 0.5223 | 0.7068 |
| 19 | weather_oracle_dfin | pooled_lgbm | 0.9788 | 0.9562 | 0.9890 |
| 20 | weather_oracle_dfout | pooled_lgbm | 0.9607 | 0.9371 | 0.9905 |
| 21 | weather_value_dfin | pooled_lgbm | 0.9799 | 0.9579 | 0.9920 |
| 22 | weather_value_dfout | pooled_lgbm | 0.8109 | 0.7878 | 0.8443 |
| 23 | lag | pooled_lgbm | 0.9965 | 0.9930 | 1.0003 |
| 32 | DF_wobs | local | 0.6970 | 0.6180 | 0.7884 |
| 33 | DF_wfcst | local | 0.6941 | 0.6113 | 0.7714 |
| 34 | DF_wnone | local | 0.5238 | 0.4728 | 0.6074 |
| 35 | weather_oracle_dfin | local | 0.9815 | 0.9632 | 0.9987 |
| 36 | weather_oracle_dfout | local | 0.9480 | 0.9280 | 0.9768 |
| 37 | weather_value_dfin | local | 0.9729 | 0.9517 | 1.0010 |
| 38 | weather_value_dfout | local | 0.8048 | 0.7674 | 0.8557 |
| 39 | lag | local | 0.9888 | 0.9847 | 1.0013 |
| 48 | DF_wobs | centralized | 0.6586 | 0.5721 | 0.7585 |
| 49 | DF_wfcst | centralized | 0.6755 | 0.5962 | 0.7624 |
| 50 | DF_wnone | centralized | 0.5927 | 0.4806 | 0.7287 |
| 51 | weather_oracle_dfin | centralized | 0.9865 | 0.9665 | 1.0053 |
| 52 | weather_oracle_dfout | centralized | 0.9815 | 0.9579 | 1.0187 |
| 53 | weather_value_dfin | centralized | 0.9737 | 0.9570 | 0.9973 |
| 54 | weather_value_dfout | centralized | 0.8420 | 0.8063 | 0.8771 |
| 55 | lag | centralized | 0.9909 | 0.9850 | 0.9962 |
| 64 | DF_wobs | fedavg | 0.5970 | 0.5160 | 0.6882 |
| 65 | DF_wfcst | fedavg | 0.5723 | 0.5000 | 0.6710 |
| 66 | DF_wnone | fedavg | 0.5465 | 0.4697 | 0.8247 |
| 67 | weather_oracle_dfin | fedavg | 0.9851 | 0.9667 | 1.0078 |
| 68 | weather_oracle_dfout | fedavg | 0.9539 | 0.9363 | 0.9810 |
| 69 | weather_value_dfin | fedavg | 0.9842 | 0.9713 | 1.0213 |
| 70 | weather_value_dfout | fedavg | 0.9451 | 0.8484 | 1.0304 |
| 71 | lag | fedavg | 1.0022 | 0.9982 | 1.0051 |
| 80 | DF_wobs | ditto | 0.7058 | 0.6050 | 0.7771 |
| 81 | DF_wfcst | ditto | 0.7099 | 0.5767 | 0.7620 |
| 82 | DF_wnone | ditto | 0.5229 | 0.4703 | 0.5899 |
| 83 | weather_oracle_dfin | ditto | 0.9748 | 0.9612 | 0.9896 |
| 84 | weather_oracle_dfout | ditto | 0.9610 | 0.8965 | 0.9855 |
| 85 | weather_value_dfin | ditto | 0.9839 | 0.9685 | 1.0002 |
| 86 | weather_value_dfout | ditto | 0.7999 | 0.7661 | 0.8507 |
| 87 | lag | ditto | 0.9941 | 0.9862 | 1.0056 |

### Claim inflation and quality sensitivity

The following fixed arm is selected in the primary cell: `local_lgbm`. Positive percentages mean improvement over the EIA reference.

| cell | pooled_improvement_pct | median_ba_improvement_pct | bas_beating_df |
|---|---|---|---|
| dfin_wfcst | 32.478 | 26.874 | 17.000 |
| dfin_wnone | 31.654 | 24.543 | 15.000 |
| dfin_wobs | 34.645 | 27.365 | 18.000 |
| dfout_wfcst | 0.701 | -9.593 | 8.000 |
| dfout_wnone | -24.552 | -37.421 | 6.000 |
| dfout_wobs | 5.218 | -0.145 | 10.000 |
| legacy_rowshift | 34.980 | 27.349 | 18.000 |

| BA | arm | screen | Median nMAE (%) | Harmed BAs (%) |
|---|---|---|---|---|
| 48 | centralized | all | 4.4628 | 95.0000 |
| 49 | centralized | quality_screened | 4.4095 | 95.0000 |
| 50 | ditto | all | 4.2746 | 95.0000 |
| 51 | ditto | quality_screened | 4.2684 | 95.0000 |
| 54 | fedavg | all | 5.8084 | 100.0000 |
| 55 | fedavg | quality_screened | 5.7229 | 100.0000 |
| 56 | local | all | 4.2786 | 80.0000 |
| 57 | local | quality_screened | 4.2726 | 80.0000 |
| 58 | local_lgbm | all | 3.9454 | 0.0000 |
| 59 | local_lgbm | quality_screened | 3.7034 | 0.0000 |
| 60 | pooled_lgbm | all | 4.1647 | 80.0000 |
| 61 | pooled_lgbm | quality_screened | 4.1126 | 80.0000 |

[Flagged BA-day counts](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/leakage/df_quality_counts.csv>): quality flags use a training-fixed five-times-median daily EIA-error threshold plus missing/nonpositive forecasts. Flags are not used in model selection. All 20 BAs remain represented after screening.

Legacy scoring references were corrected to the same exact-timestamp 168-hour comparator and training MASE denominator as all other cells. All 24 originals and SHA receipts are retained under `outputs/leakage/reference_corrections/`; model yhat arrays and model nMAE are unchanged.

These are revised-protocol comparisons, not an exact replication of the old 25.3% headline. Neural DF contrasts also change the residual anchor. The legacy contrast includes row dropping, duplicated civil-hour handling and unrestricted row shifts; it does not isolate DST alone. Forecast/observed grid-versus-station representativeness and per-cell tuning also limit causal interpretation.

### Primary-eligibility coverage sensitivity

The secondary run restores all rows usable by the deployable primary tier, without conditioning on EIA-forecast or observed-weather availability. Hyperparameters stay fixed from the main primary cell; early stopping uses the expanded validation set. Its full-row nMAE has its own training denominator. Shared-row ratios use the main denominator and identical target rows; these compare fitting protocols rather than a pure causal mask effect. No main or cold-start choice is changed.

| arm | Median nMAE (%) | harm_share_vs_local_lgbm_all_eligible | shared_error_ratio_median | shared_error_ratio_ci_lower | shared_error_ratio_ci_upper |
|---|---|---|---|---|---|
| centralized | 4.4460 | 0.9500 | 1.0000 | 0.9959 | 1.0052 |
| ditto | 4.3434 | 1.0000 | 1.0186 | 1.0126 | 1.0238 |
| fedavg | 5.8217 | 1.0000 | 0.9986 | 0.9887 | 1.0064 |
| local | 4.3067 | 0.9000 | 1.0085 | 0.9934 | 1.0130 |
| local_lgbm | 3.9534 | 0.0000 | 1.0012 | 0.9970 | 1.0026 |
| pooled_lgbm | 4.1667 | 0.8000 | 0.9964 | 0.9920 | 1.0019 |

[Exact mask-drop counts](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/primary_coverage/cohort_drop_reasons.csv>) · [Restored row counts](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/primary_coverage/cohort_coverage.csv>)

### Training budgets

Every neural full-history arm has the same 30-epoch maximum per BA; Ditto spends two global and one personal epoch per round. Validation patience is three epochs/rounds, and all executed gradient steps are logged. Selected epoch counts can differ across local BAs and seeds.

| Arm | Seeds | Selected unit | Selected range | Max epochs/BA | Executed gradient steps (sum seeds) | Selected-fit task seconds (sum seeds) |
|---|---|---|---|---|---|---|
| centralized | 5 | epoch | 7-22 | 30 | 96944 | 423.56 |
| ditto | 5 | round | 3-10 | 30 | 180765 | 561.11 |
| fedavg | 5 | round | 1-9 | 30 | 124527 | 484.04 |
| local | 5 | epoch | 1-10 | 30 | 48460 | 220.30 |
| local_lgbm | 1 | tree | 500-tree cap | n/a | n/a (tree learner) | 34.29 |
| pooled_lgbm | 1 | tree | 500-tree cap | n/a | n/a (tree learner) | 31.26 |

[Per-cell/arm/seed training budgets](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/leakage/training_budgets.csv>) · [Every grid candidate and duration](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/leakage/selection_budgets.csv>) · [Frozen settings](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/leakage/frozen_settings.json>)

## Cold-start gate and full validation

The April-1/k30/seed0 pooled-transfer gate fails: median pooled/local ratio 0.9956067; eight of 20 BAs improve by at least 5%, below the required twelve. Full validation nevertheless follows the specified negative-result path. The author decides whether this remains a headline contribution.

Gate nMAEs are percentages; the last column is a dimensionless ratio.

| ba_id | fed_ft | fed_prox_ft | local_lgbm | pool_ft | pool_ft_over_local_lgbm |
|---|---|---|---|---|---|
| AZPS | 6.4375 | 6.4572 | 10.8325 | 10.3936 | 0.9595 |
| BPAT | 6.6348 | 6.6281 | 2.8881 | 4.2154 | 1.4596 |
| CISO | 4.4285 | 4.4308 | 4.2919 | 6.1483 | 1.4325 |
| CPLE | 6.1356 | 6.1434 | 12.4301 | 7.5945 | 0.6110 |
| DUK | 5.5769 | 5.5723 | 8.2061 | 5.7030 | 0.6950 |
| ERCO | 5.4865 | 5.4852 | 9.5121 | 5.0233 | 0.5281 |
| FPC | 7.0884 | 7.0953 | 10.5142 | 7.2451 | 0.6891 |
| FPL | 6.7044 | 6.7154 | 9.9401 | 9.6496 | 0.9708 |
| ISNE | 11.9440 | 11.9448 | 9.0015 | 15.7479 | 1.7495 |
| LGEE | 13.1873 | 13.2024 | 7.8264 | 10.1013 | 1.2907 |
| MISO | 18.5111 | 18.5898 | 5.9221 | 13.0324 | 2.2006 |
| NEVP | 4.0390 | 4.0427 | 11.3620 | 4.4288 | 0.3898 |
| NYIS | 22.4120 | 22.4482 | 5.0378 | 12.0814 | 2.3981 |
| PACE | 17.6870 | 17.6361 | 3.5328 | 4.0082 | 1.1346 |
| PJM | 10.1792 | 10.1966 | 5.0908 | 7.3227 | 1.4384 |
| PSCO | 16.7254 | 16.7736 | 5.1204 | 7.6451 | 1.4931 |
| SOCO | 4.6850 | 4.6892 | 10.5613 | 5.4700 | 0.5179 |
| SRP | 6.8366 | 6.8394 | 14.3031 | 5.1881 | 0.3627 |
| SWPP | 7.1194 | 7.1361 | 8.1260 | 8.2921 | 1.0204 |
| TVA | 6.1212 | 6.1343 | 8.1501 | 7.2394 | 0.8883 |

Full validation has 7920 arm-fold rows: 20 BAs x four dates x three seeds x three histories x eleven arms. All 19 donors exclude the target. Ratios are formed per onboarding after averaging seeds, then averaged within BA across onboarding dates before BA medians. Local-best and per-k global arm choices are frozen in the preregistration.

Zero-shot means no model-weight updates; its target normalization still uses the label-derived k-day fitting history. It is not zero target observations. Shared preprocessing/normalization is outside per-variant timers, and model traffic is computed payload accounting rather than a metered network trial.

| arm | 30 | 90 | 365 |
|---|---|---|---|
| avg_local_fed | 5.406 | 5.579 | 3.846 |
| ditto_join | 6.203 | 10.047 | 4.045 |
| eia_df | 3.224 | 3.220 | 3.207 |
| fed_ft | 5.736 | 7.236 | 4.097 |
| fed_prox_ft | 5.705 | 7.343 | 4.054 |
| fed_zs | 12.633 | 24.788 | 5.827 |
| local_lgbm | 6.129 | 5.615 | 3.804 |
| local_mlp | 7.651 | 8.085 | 4.215 |
| pool_ft | 6.091 | 6.763 | 4.071 |
| pool_zs | 10.009 | 13.266 | 4.890 |
| seasonal_naive | 9.118 | 9.355 | 9.280 |

### Per-BA nMAE (%) at k=30

| ba_id | avg_local_fed | ditto_join | eia_df | fed_ft | fed_prox_ft | fed_zs | local_lgbm | local_mlp | pool_ft | pool_zs | seasonal_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AZPS | 42.849 | 42.806 | 4.004 | 79.036 | 79.401 | 241.977 | 7.335 | 26.805 | 114.159 | 325.530 | 9.640 |
| BPAT | 3.454 | 3.334 | 2.142 | 3.303 | 3.275 | 5.093 | 4.679 | 3.987 | 3.273 | 4.362 | 7.613 |
| CISO | 4.304 | 4.612 | 7.041 | 4.627 | 4.666 | 7.465 | 4.786 | 4.763 | 4.616 | 9.019 | 6.659 |
| CPLE | 6.524 | 6.550 | 3.858 | 6.478 | 6.437 | 15.875 | 7.736 | 9.848 | 7.106 | 10.156 | 14.085 |
| DUK | 6.131 | 8.913 | 2.719 | 7.590 | 7.686 | 25.455 | 6.263 | 8.074 | 8.662 | 14.751 | 10.976 |
| ERCO | 8.341 | 10.492 | 2.367 | 11.084 | 10.985 | 41.615 | 6.234 | 10.189 | 10.902 | 23.988 | 9.457 |
| FPC | 6.974 | 7.515 | 24.002 | 7.132 | 7.103 | 8.163 | 7.630 | 7.425 | 6.453 | 7.127 | 11.258 |
| FPL | 6.030 | 6.335 | 3.267 | 6.020 | 5.970 | 6.492 | 6.936 | 6.919 | 6.190 | 8.390 | 8.605 |
| ISNE | 7.667 | 9.054 | 2.674 | 10.017 | 10.049 | 11.749 | 6.913 | 8.272 | 7.806 | 12.996 | 10.180 |
| LGEE | 5.406 | 6.071 | 8.268 | 5.360 | 5.298 | 14.396 | 6.799 | 8.581 | 6.295 | 10.788 | 12.042 |
| MISO | 3.836 | 4.340 | 2.753 | 4.720 | 4.680 | 12.066 | 4.495 | 6.258 | 4.911 | 6.977 | 6.751 |
| NEVP | 5.041 | 7.234 | 6.882 | 5.396 | 5.428 | 24.960 | 5.723 | 7.463 | 10.279 | 24.012 | 8.410 |
| NYIS | 4.454 | 5.877 | 3.180 | 5.541 | 5.503 | 13.729 | 4.559 | 6.329 | 5.392 | 11.460 | 7.647 |
| PACE | 3.660 | 3.622 | 4.114 | 3.805 | 3.793 | 8.291 | 4.195 | 5.719 | 3.573 | 5.728 | 5.329 |
| PJM | 4.200 | 5.178 | 3.459 | 4.502 | 4.510 | 10.117 | 5.238 | 6.991 | 5.095 | 9.862 | 8.138 |
| PSCO | 5.406 | 5.874 | 5.995 | 5.931 | 5.907 | 10.921 | 5.910 | 7.839 | 5.698 | 8.747 | 8.779 |
| SOCO | 6.385 | 9.367 | 1.746 | 8.226 | 8.497 | 42.302 | 6.025 | 8.297 | 5.992 | 13.655 | 10.204 |
| SRP | 46.491 | 39.687 | 3.062 | 85.935 | 87.376 | 242.566 | 7.924 | 13.863 | 36.174 | 148.058 | 9.520 |
| SWPP | 4.632 | 4.833 | 2.229 | 4.531 | 4.553 | 10.414 | 5.766 | 7.091 | 4.559 | 7.529 | 8.441 |
| TVA | 5.198 | 4.679 | 2.230 | 5.265 | 5.171 | 13.200 | 6.466 | 7.843 | 5.529 | 8.529 | 11.888 |

### Per-BA nMAE (%) at k=90

| ba_id | avg_local_fed | ditto_join | eia_df | fed_ft | fed_prox_ft | fed_zs | local_lgbm | local_mlp | pool_ft | pool_zs | seasonal_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AZPS | 29.850 | 76.318 | 4.102 | 54.572 | 57.588 | 285.573 | 6.555 | 14.688 | 71.222 | 383.811 | 9.706 |
| BPAT | 3.380 | 4.080 | 2.113 | 3.700 | 3.659 | 9.637 | 3.994 | 4.134 | 3.546 | 7.128 | 7.636 |
| CISO | 4.539 | 6.540 | 7.065 | 5.186 | 5.303 | 9.597 | 4.842 | 6.026 | 4.904 | 11.822 | 6.825 |
| CPLE | 7.299 | 10.445 | 3.959 | 8.945 | 9.001 | 34.287 | 7.211 | 9.789 | 9.098 | 17.249 | 14.500 |
| DUK | 5.620 | 9.691 | 2.729 | 6.953 | 7.300 | 28.992 | 5.556 | 7.921 | 7.107 | 16.355 | 11.087 |
| ERCO | 8.967 | 12.833 | 2.369 | 13.076 | 14.036 | 69.908 | 6.072 | 7.482 | 13.297 | 38.954 | 9.457 |
| FPC | 8.630 | 11.264 | 24.201 | 11.296 | 11.031 | 9.442 | 7.550 | 8.396 | 6.849 | 7.473 | 11.212 |
| FPL | 7.251 | 9.964 | 3.277 | 9.222 | 9.381 | 9.699 | 6.596 | 9.379 | 6.677 | 8.578 | 8.554 |
| ISNE | 6.749 | 10.756 | 2.642 | 8.268 | 9.165 | 20.842 | 6.792 | 8.249 | 8.361 | 16.307 | 10.591 |
| LGEE | 6.156 | 10.164 | 8.231 | 7.543 | 7.424 | 28.739 | 6.297 | 8.443 | 7.305 | 13.225 | 12.212 |
| MISO | 3.404 | 5.709 | 2.756 | 4.175 | 4.275 | 16.025 | 3.718 | 4.926 | 3.792 | 11.313 | 6.946 |
| NEVP | 5.365 | 14.874 | 7.181 | 7.289 | 7.386 | 36.633 | 4.795 | 8.866 | 9.701 | 26.203 | 8.900 |
| NYIS | 5.128 | 10.130 | 3.132 | 7.184 | 7.889 | 24.986 | 4.537 | 6.679 | 5.514 | 11.332 | 8.022 |
| PACE | 3.333 | 6.112 | 4.317 | 4.183 | 4.607 | 16.704 | 3.963 | 4.789 | 3.767 | 7.745 | 5.545 |
| PJM | 4.899 | 7.982 | 3.505 | 6.455 | 6.731 | 21.223 | 4.835 | 6.352 | 5.749 | 11.595 | 8.385 |
| PSCO | 5.538 | 7.215 | 6.090 | 5.946 | 5.969 | 24.590 | 6.195 | 10.054 | 6.664 | 13.306 | 9.253 |
| SOCO | 5.851 | 11.622 | 1.724 | 7.801 | 6.993 | 59.056 | 5.341 | 9.130 | 8.465 | 17.715 | 10.297 |
| SRP | 33.717 | 99.557 | 3.162 | 62.036 | 66.533 | 298.193 | 6.390 | 11.603 | 33.963 | 181.959 | 9.473 |
| SWPP | 4.267 | 5.887 | 2.278 | 4.539 | 4.450 | 19.727 | 4.860 | 6.400 | 5.344 | 10.943 | 8.796 |
| TVA | 5.311 | 7.188 | 2.249 | 6.319 | 6.208 | 27.829 | 5.674 | 6.748 | 5.957 | 13.382 | 12.184 |

### Per-BA nMAE (%) at k=365

| ba_id | avg_local_fed | ditto_join | eia_df | fed_ft | fed_prox_ft | fed_zs | local_lgbm | local_mlp | pool_ft | pool_zs | seasonal_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AZPS | 3.821 | 4.062 | 4.079 | 4.064 | 4.081 | 6.474 | 3.952 | 4.274 | 4.078 | 5.527 | 9.663 |
| BPAT | 2.811 | 2.868 | 2.137 | 2.975 | 2.932 | 6.149 | 2.914 | 3.146 | 2.947 | 4.542 | 7.724 |
| CISO | 3.348 | 3.626 | 7.053 | 3.503 | 3.507 | 6.180 | 3.499 | 3.715 | 3.586 | 7.027 | 6.896 |
| CPLE | 4.661 | 4.792 | 3.914 | 4.960 | 4.864 | 6.307 | 4.804 | 5.177 | 5.095 | 5.749 | 14.263 |
| DUK | 3.871 | 4.029 | 2.721 | 4.129 | 4.028 | 5.221 | 3.993 | 4.147 | 4.065 | 4.418 | 11.010 |
| ERCO | 4.195 | 4.414 | 2.307 | 4.500 | 4.310 | 5.669 | 4.199 | 4.592 | 4.393 | 4.551 | 9.236 |
| FPC | 5.015 | 5.156 | 23.852 | 5.255 | 5.213 | 7.575 | 5.176 | 5.346 | 5.217 | 6.032 | 10.992 |
| FPL | 4.102 | 4.474 | 3.240 | 4.692 | 4.605 | 7.256 | 3.976 | 4.718 | 4.705 | 5.861 | 8.503 |
| ISNE | 4.767 | 5.021 | 2.639 | 5.088 | 4.966 | 5.861 | 4.850 | 5.320 | 5.138 | 5.273 | 10.283 |
| LGEE | 4.381 | 4.318 | 8.266 | 4.541 | 4.415 | 5.792 | 4.652 | 4.749 | 4.548 | 5.229 | 12.113 |
| MISO | 2.473 | 2.573 | 2.724 | 2.607 | 2.560 | 3.373 | 2.568 | 2.747 | 2.592 | 3.243 | 6.779 |
| NEVP | 3.304 | 3.764 | 7.252 | 3.615 | 3.960 | 5.242 | 3.305 | 4.157 | 3.862 | 4.525 | 9.048 |
| NYIS | 3.266 | 3.337 | 3.173 | 3.422 | 3.314 | 3.928 | 3.421 | 3.684 | 3.443 | 3.623 | 7.865 |
| PACE | 3.030 | 3.150 | 4.327 | 3.799 | 3.601 | 4.044 | 2.903 | 3.596 | 3.146 | 3.733 | 5.569 |
| PJM | 3.222 | 3.288 | 3.518 | 3.418 | 3.256 | 4.133 | 3.355 | 3.570 | 3.405 | 3.479 | 8.323 |
| PSCO | 4.948 | 5.210 | 6.234 | 5.225 | 5.095 | 5.958 | 5.019 | 5.746 | 5.386 | 5.729 | 9.323 |
| SOCO | 3.480 | 3.482 | 1.736 | 3.736 | 3.622 | 4.617 | 3.642 | 3.856 | 3.706 | 4.157 | 10.086 |
| SRP | 3.979 | 5.131 | 3.152 | 5.131 | 5.073 | 11.129 | 3.656 | 5.463 | 5.383 | 8.584 | 9.357 |
| SWPP | 3.909 | 7.039 | 2.211 | 5.643 | 6.272 | 40.086 | 3.166 | 5.561 | 9.156 | 37.420 | 8.555 |
| TVA | 3.494 | 3.531 | 2.244 | 3.736 | 3.567 | 4.957 | 3.966 | 3.804 | 3.790 | 4.166 | 12.036 |

### Transfer/federation/personalization breakdown

TG = local-best/pool-FT; FC = Fed-FT/pool-FT; PE = Fed-FT/selected-personalized; NFB = local-best/selected-federated-or-hybrid. TG/PE/NFB above one indicate gain; FC below one indicates lower federation cost. Gain harm is strictly below 0.98, not the reciprocal of a 1.02 error threshold.

Gain and error ratios are averaged separately across onboarding dates; one aggregate cannot be inverted to obtain the other or a percentage error reduction.

| BA | k | quantity | median | ci_lower | ci_upper | harm_share |
|---|---|---|---|---|---|---|
| 0 | 30 | TG | 1.0694 | 0.9913 | 1.1831 | 0.3000 |
| 1 | 30 | FC | 0.9983 | 0.9685 | 1.0229 | 0.3000 |
| 2 | 30 | PE | 1.0044 | 0.9975 | 1.0070 | 0.0000 |
| 3 | 30 | NFB | 1.0989 | 1.0662 | 1.1617 | 0.2000 |
| 15 | 90 | TG | 0.9155 | 0.8338 | 0.9512 | 0.8000 |
| 16 | 90 | FC | 1.0728 | 1.0174 | 1.1247 | 0.6500 |
| 17 | 90 | PE | 0.9994 | 0.9728 | 1.0174 | 0.3500 |
| 18 | 90 | NFB | 1.0246 | 0.9460 | 1.0692 | 0.3500 |
| 30 | 365 | TG | 0.9654 | 0.9309 | 0.9779 | 0.7500 |
| 31 | 365 | FC | 0.9985 | 0.9784 | 1.0129 | 0.1500 |
| 32 | 365 | PE | 1.0231 | 1.0127 | 1.0477 | 0.1000 |
| 33 | 365 | NFB | 1.0266 | 1.0081 | 1.0343 | 0.2000 |

| hypothesis | p_raw_descriptive | p_holm_descriptive |
|---|---|---|
| H1 | 0.999999 | 0.999999 |
| H2@30 | 0.000425 | 0.001701 |
| H2@90 | 0.337111 | 0.674223 |
| H3 | 0.147126 | 0.441379 |

The four Holm-adjusted validation p values are descriptive after model selection, not confirmatory evidence. H3 averages ratios over all k/onboarding dates within BA. Per-BA history coverage, load variability and training-weather climate distances are reported as descriptive associations only.

The original v4 fixed Fed-FT/local-LightGBM criterion is retained below as a descriptive secondary analysis; it is distinct from the latest CS.4 selected-arm NFB.

| k | quantity | median | ci_lower | ci_upper | n_bas | resamples | seed | any_error_harmed_BAs | v4_diagnostic_pass | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | fed_ft/local_lgbm | 1.0327 | 0.9070 | 1.2298 | 20 | 10000 | 2026 | 11 | False | Original fixed-arm v4 criterion; descriptive secondary after latest CS.4 amendment |
| 90 | fed_ft/local_lgbm | 1.2461 | 1.1531 | 1.5664 | 20 | 10000 | 2026 | 17 | False | Original fixed-arm v4 criterion; descriptive secondary after latest CS.4 amendment |

The added 50/50 local-plus-pooled control uses already-saved validation predictions and changes no selected arm or primary hypothesis. Its paired comparison does not establish a federation-specific advantage for the positive 30-day hybrid result.

| k | quantity | median | ci_lower | ci_upper | harm_share | harm_definition |
|---|---|---|---|---|---|---|
| 30 | fed_hybrid_over_pooled_hybrid | 1.0075 | 0.9843 | 1.0229 | 0.3000 | error ratio >1.02 |
| 30 | pooled_hybrid_over_local | 0.9068 | 0.8625 | 0.9789 | 0.2500 | error ratio >1.02 |
| 30 | local_over_pooled_hybrid | 1.1286 | 1.0424 | 1.1879 | 0.1500 | gain ratio <0.98 |
| 90 | fed_hybrid_over_pooled_hybrid | 1.0351 | 0.9954 | 1.0753 | 0.5500 | error ratio >1.02 |
| 90 | pooled_hybrid_over_local | 0.9700 | 0.9170 | 1.0187 | 0.3000 | error ratio >1.02 |
| 90 | local_over_pooled_hybrid | 1.0608 | 1.0052 | 1.1043 | 0.2000 | gain ratio <0.98 |
| 365 | fed_hybrid_over_pooled_hybrid | 0.9978 | 0.9915 | 1.0028 | 0.0500 | error ratio >1.02 |
| 365 | pooled_hybrid_over_local | 0.9709 | 0.9650 | 0.9916 | 0.2000 | error ratio >1.02 |
| 365 | local_over_pooled_hybrid | 1.0304 | 1.0112 | 1.0369 | 0.2000 | gain ratio <0.98 |

[History/load/climate descriptors](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/cold_start/per_ba_characteristics.csv>) · [Descriptive associations](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/cold_start/descriptive_associations.csv>) · [Per-arm bytes and durations](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/validation_b/cold_start/bytes.csv>)

## Compute and artifacts

| Measure | Value |
|---|---|
| successful_grid_fit_seconds | 16143.447799099986 |
| successful_additional_seed_fit_seconds | 8373.641172299995 |
| grid_candidates_without_time | 0 |
| additional_fits_without_time | 0 |
| accounting | Sum of measured task durations under concurrent load, not elapsed wall time or isolated latency. Seed-0 selected fits are counted in their selection grids only. Incomplete failed fits have UNKNOWN unlogged compute and are excluded. |
| selected_arm_fit_and_inference_seconds | 71117.16064680033 |
| all_unique_adaptation_variant_seconds_including_selection | 71968.29591420027 |
| all_unique_donor_fit_seconds_including_selection | 51651.26267099996 |
| gate_unique_donor_fit_seconds | 5816.711963400008 |
| gate_adaptation_fit_inference_seconds | 7.065572099985729 |

Time sums are measured task durations under concurrent execution, not elapsed wall time, isolated latency or metered CPU-core hours. Cached fits are counted once; incomplete failed/terminated fit time is UNKNOWN and excluded. Donor pretraining, target onboarding, continuing-donor traffic and pooled raw-array bytes are distinct quantities. Torch workers use one CPU thread; worker defaults account for both physical RAM and Windows commit headroom. No synthetic work is used to inflate CPU utilization.

Five exportable PDF/PNG figures were rendered and visually checked. [leakage_waterfall](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/figures/leakage_waterfall.pdf>) · [per_ba_ratio_vs_df](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/figures/per_ba_ratio_vs_df.pdf>) · [ratio_vs_k](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/figures/ratio_vs_k.pdf>) · [harm_share](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/figures/harm_share.pdf>) · [decomposition_bars](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/figures/decomposition_bars.pdf>).

## Draft preregistration and remaining author decisions

[Draft prereg_b.yaml](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/configs/prereg_b.yaml>)

SHA-256: `87cab68c5f8c804ee10f1538beb16a3909f8b948cb8cdafc2eeb0c1f053c7d23`.

**STOPPED FOR AUTHOR APPROVAL.** Approve this exact hash before any holdout target access. The draft explicitly proposes the latest CS.4 NFB criterion as primary and retains v4's fixed Fed-FT/LightGBM criterion as secondary; this amendment also requires explicit author approval. No approved freeze has been created.

After approval: configure the guarded H1 scoring run, then H2 with its matching H1 receipt; complete manuscript and author-query updates, standalone benchmark reproduction, datasheet/licence decisions and draft DOI reservation. Current development runners deliberately refuse non-validation execution even after the guard until that scoring configuration is implemented. Repo-owner consent, authorship, venue/employer review and any public release remain author decisions.

Literature limits: obtain the Tang full text and complete any desired institutional/manual follow-up before priority claims. Forecast/observed weather use one representative station and a nearby model grid point per BA, which introduces representativeness differences. BA-bootstrap uncertainty treats operators as resampling units and does not model all spatial dependence. No formal privacy or economic benefit is established.

Demand availability uses a modeled one-hour publication lag on a pinned retrospective release. Historical as-of demand vintages were not reconstructed; the study does not establish an exact real-time ingestion or revision guarantee.
