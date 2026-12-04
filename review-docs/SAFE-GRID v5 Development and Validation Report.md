# SAFE-GRID v5 development and validation report

Canonical checkout `C:\Users\manoj\Desktop\Freevidya\SAFE-GRID`. All commits are local. The tracked `results/` tree matches `27e8e81`.

## Backup and commits

The dated ZIP contains 364,343 entries, including the Git metadata, environment, data, outputs, logs, and results. SHA-256 `de52fa6c9ff6ab98e5ae2a8e785703119cbd111a2c98c24540210538822bafe0`.

[ZIP backup](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID-backup-20261109-230729.zip>) · [SHA-256 sidecar](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID-backup-20261109-230729.zip.sha256>)

| Task | Local branch | Commit | Message | Full pytest suite |
|---|---|---|---|---:|
| 1 · T0.2 | `paper-a-daily` | `ee678dba4d91e91688b58dac0ab287b83338d7a7` | Archive the daily replication source on its paper branch | — |
| 1 · T0.3 | `pilot-cli` | `018cfd68fab0adb734b0541539c2014217c508ac` | Preserve pilot CLI and commercial pilot assets on their own branch | — |
| 1 · T0.4 | `1.0.0` | `d7a4f5b848242cf78e00f188ea17b1d5d2d42fb6` | Normalize repository text to LF | — |
| 2 · N1 | `1.0.0` | `ce5daeba1b477c0e2b91833cf50021deb458ca55` | Upload the global Ditto copy and retain local personalization | 90 passed |
| 3 · N2 | `1.0.0` | `0c463aa4c6fbee18e5a6f29c5e5e9b6238be3577` | Tune each neural arm on median per-BA validation nMAE | 91 passed |
| 4 · N3 | `1.0.0` | `9dde983e698e93145f510dd04f4108bf45bdc43b` | Join NOAA and EIA weather by verified UTC instants | 96 passed |
| 5 · N4 | `1.0.0` | `07b96adccb0f95311e9e46095df9f9dc3c4fb1b4` | Gate proposed stations and reject synthetic weather | 98 passed |
| 6 · Data and protocol | `1.0.0` | `2b4476994df0d1a4bf4aeebd9d29ea29536af2d8` | Build the sealed Paper B UTC protocol and match neural budgets | 104 passed |
| 7 · Validation gate | `1.0.0` | `45d3f5772164bb99be4ce0ee1d6b0e8b9775d7f7` | Run the six-arm T0 gate on 2024 validation | 104 passed |

The final suite passed **104 tests with 0 failures**. The two existing NumPy warnings come from the horizon smoke test. The first N3 fixture run failed for all five BAs because the source DATE clock can disagree with the UTC METAR field around spring DST. Parsing the explicit UTC observation resolved those failures.

### Changed files by commit

- **1 · T0.2** (`ee678db`) · `legacy/v1_code/publication/PROTOCOL.md`, `legacy/v1_code/publication/evaluate.py`, `legacy/v1_code/publication/experiment.py`, `legacy/v1_code/publication/explain_sensitivity.py`, `legacy/v1_code/publication/test_protocol.py`
- **1 · T0.3** (`018cfd6`) · `commercial/ARCHITECTURE.md`, `commercial/IMPLEMENTATION_PLAN.md`, `commercial/README.md`, `commercial/configs/pilot_default.yaml`, `commercial/docker/README.md`, `commercial/fixtures/synthetic_pilot_day.csv`, `commercial/guardrails/CLAIM_LEDGER.md`, `commercial/guardrails/LANGUAGE.md`, `commercial/guardrails/PILOT_DATA_POLICY.md`, `commercial/guardrails/PUBLIC_DATA_POLICY.md`, `commercial/guardrails/ROI_WORDING.md`, `commercial/ops/LEGAL_CHECKLIST.md`, `commercial/ops/PILOT_PLAYBOOK.md`, `commercial/phases/PHASE0_CHECKLIST.md`, `commercial/website/README.md`, `pyproject.toml`, `safegrid/cli.py`, `safegrid/pilot/__init__.py`, `safegrid/pilot/audit.py`, `safegrid/pilot/baseline.py`, `safegrid/pilot/commands.py`, `safegrid/pilot/metrics.py`, `safegrid/pilot/schema.py`, `safegrid/pilot/validate.py`, `tests/test_pilot.py`
- **1 · T0.4** (`d7a4f5b`) · `.gitattributes`, `safegrid/federated/compression_runner.py`
- **2 · N1** (`ce5daeb`) · `safegrid/federated/flower_client.py`, `tests/test_fl_smoke.py`
- **3 · N2** (`0c463aa`) · `safegrid/evaluation/metrics.py`, `safegrid/federated/metrics_fl.py`, `safegrid/federated/partitions.py`, `safegrid/federated/runner.py`, `scripts/tune_fl_hparams.py`, `tests/test_fl_tuning.py`
- **4 · N3** (`9dde983`) · `safegrid/data/builder.py`, `safegrid/data/eia930_bulk.py`, `safegrid/data/noaa.py`, `tests/data/dst_sources.md`, `tests/data/eia930_2024_dst.csv`, `tests/data/lcd_2024_dst.csv`, `tests/test_eia930_bulk.py`, `tests/test_noaa.py`
- **5 · N4** (`07b96ad`) · `configs/data/eia930_featured.yaml`, `configs/data/eia930_featured_smoke.yaml`, `docs/DATASET_CARD_eia930_v1.md`, `safegrid/data/builder.py`, `safegrid/data/noaa.py`, `tests/test_noaa.py`
- **6 · Data and protocol** (`2b44769`) · `configs/data/eia930_v5.yaml`, `configs/experiments/eia930_v5_gate.yaml`, `configs/forecast_task.yaml`, `docs/PAPER_B_PROTOCOL.md`, `safegrid/config/forecast_task.py`, `safegrid/data/builder.py`, `safegrid/data/eia930_bulk.py`, `safegrid/data/eia930_v5.py`, `safegrid/data/holdout.py`, `safegrid/federated/loop.py`, `safegrid/federated/partitions.py`, `safegrid/federated/runner.py`, `safegrid/federated/validation.py`, `safegrid/models/fed_residual_mlp.py`, `scripts/tune_fl_hparams.py`, `tests/test_fl_tuning.py`, `tests/test_forecast_task.py`, `tests/test_paper_b_protocol.py`
- **7 · Validation gate** (`45d3f57`) · `scripts/run_validation_gate.py`

## Publication source and station check

| Paper A file | SHA-256 | Run manifest |
|---|---|---|
| `experiment.py` | `cafbc152a80446a8e1152e31a67b58565f5850efc83fce23ae4c24a784d5642c` | Match |
| `PROTOCOL.md` | `0673f69d9cceee51e14690892adffddc9b0b5a71273a0cc92561f211c17a90bb` | Match |
| `evaluate.py` | `40bbd910b80205daecc2c2268c9e6650acc8eec83945d1fdeb87a6afa31d6245` | Match |
| `explain_sensitivity.py` | `2d6b9dd78456617a9cf7e6ad9f4e45d17278acfcf61cc877725ae89873f13b0c` | UNKNOWN · no manifest entry |
| `test_protocol.py` | `b21bf9232ff0f251c375faeb56f66cdb687178c15a6f1931198c637e47e5acac` | UNKNOWN · no manifest entry |

The three recorded hashes match the committed Git blobs byte for byte. The other two files are preserved as supplied.

Salt Lake City International Airport for PACE is **WBAN 24127 / GHCN USW00024127**. The active PACE mapping remains Spokane pending an approved change. [NCEI station record](https://www.ncei.noaa.gov/cdo-web/datasets/GHCND/stations/GHCND%3AUSW00024127/detail) · [NCEI hourly station list](https://www.ncei.noaa.gov/sites/default/files/2025-11/TMY%20Appendix%20to%20User%20Guide%20-%2010.30.25.pdf)

## Data rebuild and timestamp coverage

The pinned Zenodo release produced **522,720 calendar rows across 20 BAs**. Train contains 347,040 rows and validation contains 175,680. No BA exceeded the 5% timestamp-missingness rule. [PUDL raw EIA-930 release 99.0.0](https://zenodo.org/records/23856424)

The shared gate cohort used 345,834 training hours and 175,186 validation hours after requiring a valid target and seasonal reference. The calendar artifact retains 771 unusable train targets and 247 unusable validation targets as missing.

H1 and H2 coverage is based on unique reported UTC timestamps. Demand-value completeness for these years is UNKNOWN because the coverage reader projects only BA and timestamp columns. Both holdouts remain sealed.

| BA | Train missing hours | Validation | H1 2025 | H2 Jan–Oct 2026 |
|---|---:|---:|---:|---:|
| AZPS | 0.000% | 0.000% | 0.000% | 0.000% |
| BPAT | 0.000% | 0.000% | 0.000% | 0.000% |
| CISO | 0.000% | 0.000% | 0.000% | 0.000% |
| CPLE | 0.000% | 0.000% | 0.000% | 0.000% |
| DUK | 0.000% | 0.000% | 0.000% | 0.000% |
| ERCO | 0.000% | 0.000% | 0.000% | 0.000% |
| FPC | 0.000% | 0.000% | 0.000% | 0.000% |
| FPL | 0.000% | 0.000% | 0.000% | 0.000% |
| ISNE | 0.000% | 0.000% | 0.000% | 0.000% |
| LGEE | 0.000% | 0.000% | 0.000% | 0.000% |
| MISO | 0.000% | 0.000% | 0.000% | 0.000% |
| NEVP | 0.000% | 0.000% | 0.000% | 0.000% |
| NYIS | 0.000% | 0.000% | 0.000% | 0.000% |
| PACE | 0.000% | 0.000% | 0.000% | 0.000% |
| PJM | 0.000% | 0.000% | 0.000% | 0.000% |
| PSCO | 0.000% | 0.000% | 0.000% | 0.000% |
| SOCO | 0.000% | 0.000% | 0.000% | 0.000% |
| SRP | 0.000% | 0.000% | 0.000% | 0.000% |
| SWPP | 0.000% | 0.000% | 0.000% | 0.000% |
| TVA | 0.000% | 0.000% | 0.000% | 0.000% |

[Development parquet](../data/processed/eia930_v5_t0_development.parquet) · [Coverage JSON](../data/processed/eia930_v5_t0_coverage.json)

## One-seed T0 validation gate

nMAE is each BA's mean absolute error divided by its mean observed validation demand. Harm means strictly higher nMAE than local LightGBM on the shared hours.

| BA | Hours | Seasonal naive | Local LightGBM | Local MLP | Pooled MLP | FedAvg | Ditto |
|---|---:|---:|---:|---:|---:|---:|---:|
| AZPS | 8,783 | 9.288% | 4.758% | 4.869% | 5.743% | 6.322% | 4.864% |
| BPAT | 8,784 | 7.134% | 3.325% | 3.344% | 3.694% | 4.350% | 3.338% |
| CISO | 8,688 | 7.319% | 3.444% | 3.681% | 4.216% | 4.398% | 3.631% |
| CPLE | 8,784 | 14.393% | 7.923% | 8.011% | 8.178% | 8.118% | 8.263% |
| DUK | 8,784 | 11.572% | 6.183% | 6.332% | 6.497% | 6.495% | 6.510% |
| ERCO | 8,784 | 8.464% | 4.360% | 4.451% | 4.869% | 5.287% | 4.548% |
| FPC | 8,784 | 10.497% | 5.990% | 6.281% | 6.740% | 7.044% | 6.685% |
| FPL | 8,635 | 8.382% | 4.581% | 4.816% | 5.263% | 5.686% | 4.888% |
| ISNE | 8,784 | 10.612% | 6.227% | 6.319% | 6.382% | 6.409% | 6.399% |
| LGEE | 8,784 | 12.950% | 7.014% | 7.097% | 7.183% | 6.983% | 7.022% |
| MISO | 8,736 | 7.453% | 3.337% | 3.369% | 3.650% | 3.907% | 3.517% |
| NEVP | 8,784 | 9.118% | 4.029% | 4.239% | 5.131% | 5.782% | 4.332% |
| NYIS | 8,778 | 8.867% | 4.734% | 4.699% | 4.812% | 4.955% | 4.684% |
| PACE | 8,784 | 6.011% | 3.491% | 3.846% | 3.613% | 3.409% | 4.400% |
| PJM | 8,690 | 9.559% | 4.460% | 4.479% | 4.668% | 4.785% | 4.439% |
| PSCO | 8,782 | 8.852% | 5.919% | 5.888% | 6.314% | 5.762% | 5.782% |
| SOCO | 8,784 | 10.338% | 5.323% | 5.332% | 5.496% | 5.709% | 5.238% |
| SRP | 8,688 | 8.995% | 4.636% | 5.864% | 8.784% | 8.502% | 6.947% |
| SWPP | 8,782 | 8.491% | 4.047% | 6.022% | 14.987% | 20.259% | 9.494% |
| TVA | 8,784 | 22.786% | 11.367% | 16.087% | 13.311% | 16.792% | 15.415% |
| **Median** | | 9.056% | 4.685% | 5.100% | 5.619% | 5.772% | 5.063% |
| **Harm share** | | 100% (20/20) | 0% (0/20) | 90% (18/20) | 100% (20/20) | 85% (17/20) | 80% (16/20) |

**Gate outcome.** Neither federated arm met the v4 median-nMAE threshold of **4.826%**. The threshold is 3% above the best local median.

### Training budgets

| Arm | Maximum neural epochs per BA | Selected checkpoint | Executed training | Gradient steps |
|---|---:|---|---|---:|
| Seasonal naive | 0 | Fixed 168-hour lag | No fitting | 0 |
| Local LightGBM | — | Median quantile | 10,000 trees across the cohort | — |
| Local MLP | 30 | 1–11 epochs across BAs | 4–14 epochs across BAs | 8,264 |
| Pooled MLP | 30 | 1 epochs | 4 epochs | 5,404 |
| FedAvg | 30 | Round 6 | 9 rounds × 3 global epochs per round | 36,612 |
| Ditto | 30 | Round 4 | 7 rounds × 2 global + 1 personal epochs per round | 28,476 |

All neural arms used batch size 256. Gradient steps include the executed passes after the best checkpoint, including both Ditto passes. The fixed gate used λ = 0.1 and early stopping on validation. The independent hyperparameter sweep is a separate experiment.

Development parquet SHA-256 `d5cb8d86fd4534aa6c2564fd7d4e08f22d890e01d87b2ab81c82eb83183358f4`. [Validation gate JSON](../outputs/publication/eia930-v5-validation-gate.json)

## Blockers and open questions

- The six proposed stations remain disabled. A T-oracle build needs station approval and an observed-coverage check. DUK's strict-build coverage is UNKNOWN pending that build.
- H1 scoring requires the author's freeze of a hashed preregistration. H2 also requires a matching H1 completion receipt.
- The six-arm result measures one seed on 2024 validation. The v4 E2 cold-start pilot is outside this run.
