# Safe-Grid research

Current code repository: https://github.com/manojpammina1/safe-grid

Current manuscript: **Safe-Grid: Input Timing and Cold-Start Transfer in
Day-Ahead Load Forecasting**.

The current Paper B study audits input timing and limited-history transfer across
20 U.S. balancing authorities. Start with the [2026-11-16 review package](reports/review_20261116/README.md)
for the manuscript, verified results, literature overlaps and reproduction evidence.
The work establishes no formal privacy guarantee or general federation superiority.

The development commands and phase descriptions below include older experiments
and prototypes. They are not the completed Paper B protocol; use its approved
configs and review evidence when assessing that study.

Apache 2.0 · PyTorch · Flower · Hydra · Optuna

---

## Quick start (Phase 0)

```powershell
# Windows
python -m pip install -e ".[dev,tracking]"
copy .env.example .env          # fill keys locally — never commit .env
.\make.ps1 test
.\make.ps1 reproduce -Seed 0
.\make.ps1 multiseed            # 5-seed mean±std smoke
```

```bash
# Linux / macOS
pip install -e ".[dev,tracking]"
make test
make reproduce SEED=0
```

Full ML stack (Phase 2+): `pip install -e ".[all]"`

---

## Repository layout

```
safegrid/                  # v2 package (active development)
  data/                    # EIA-930, NOAA, ERCOT ETL + builder
  features/                # temporal, lags, rolling, weather
  models/                  # baselines + CGA (Phase 2)
  training/                # trainer, seeds, W&B tracking
  evaluation/              # CV, metrics, DM+HLN, conformal, bootstrap
  privacy/                 # DP-SGD, DP-FedAvg (Phase 4)
  federated/               # Flower clients/strategies (Phase 3)
  reports/                 # figures + tables (Phase 7)
configs/                   # Hydra configs
scripts/                   # build_data, run_experiment, reproduce
tests/                     # unit tests (CI)
docs/PHASE0_VENUE_SCAN.md  # Week 1 venue + toolchain scan

# v1 reference (archived under legacy/)
legacy/v1_notebook/        # Original TensorFlow notebook
legacy/v1_code/            # dataset_alignment.py, _post_run_patch.py
legacy/v1_data/aligned/    # Victoria / Household / Panama daily CSVs
```

---

## Phase 0 acceptance criteria

| Criterion | Status |
|-----------|--------|
| `make test` / `make.ps1 test` passes | ✅ |
| `make reproduce SEED=0` end-to-end (1-month sample) | ✅ |
| `make multiseed` — 5-seed mean±std smoke | ✅ |
| Metrics, DM+HLN, bootstrap, conformal, CV unit-tested | ✅ |
| W&B wired (`.env` + offline/disabled in CI) | ✅ |
| Compute capacity confirmed | ⬜ [COMPUTE_BUDGET.md](docs/COMPUTE_BUDGET.md) |

**Full step-by-step gate:** [docs/PHASE0_CHECKLIST.md](docs/PHASE0_CHECKLIST.md)

---

## Configuration

Experiments are driven by Hydra configs under `configs/`:

```bash
python scripts/build_data.py --config-name sample_1mo
python scripts/run_experiment.py --config-name eia930_naive
python scripts/run_experiment.py --config-name phase0_sample_1mo_reproduce experiment.seed=42
```

**Logging:** All flows log progress to stdout. See [docs/LOGGING.md](docs/LOGGING.md).

```powershell
$env:LOG_LEVEL = "DEBUG"
$env:LOG_TO_FILE = "1"
.\make.ps1 build-data -DataConfig eia930_smoke
```

Or via CLI:

```bash
safegrid data --config sample_1mo
safegrid experiment --config eia930_naive
```

See [docs/EXPERIMENT_NAMING.md](docs/EXPERIMENT_NAMING.md) for all config names.

---

## v1 reproduction (legacy notebook)

The original federated framework (TensorFlow, Victoria/Household/Panama daily data) lives under `legacy/`. See [legacy/README.md](legacy/README.md).

```powershell
.\setup.ps1
jupyter notebook legacy/v1_notebook/final_update_feder.ipynb
python legacy/v1_code/_post_run_patch.py
```

---

## Data connections (EIA / NOAA)

```powershell
.\make.ps1 connections
```

| Key | Required for default build? | Role |
|-----|---------------------------|------|
| `EIA_API_KEY` | **No** (`source: bulk_csv`) | EIA Open Data API v2 when `source: api` |
| `NOAA_API_TOKEN` | **No** (LCD v2 CSV is primary) | CDO v2 token check; optional for hourly JSON fallback |

---

## Timeline

The current cybersecurity dissertation controls are documented in
[CONTROL_EXPERIMENTS_README.txt](docs/dissertation/CONTROL_EXPERIMENTS_README.txt).
They use separate outputs and preserve the frozen forecasting study. The reused
2025–2026 dates are exploratory; the prospective protocol remains a draft. These
controls do not establish novelty or superiority for the proposed coupled gate.

20-week plan targeting **IEEE Transactions on Smart Grid**. Current phase: **1–2 (data + baselines)**.

**Professor review:** curated experiment metrics → [docs/RESULTS_FOR_REVIEW.md](docs/RESULTS_FOR_REVIEW.md) · [results/REVIEW_SUMMARY.md](results/REVIEW_SUMMARY.md)

Deferred ideas → [legacy/v1_results/paper2_ideas.md](legacy/v1_results/paper2_ideas.md)

---

## License

Code: [Apache License 2.0](LICENSE). Dataset licenses documented per source in Phase 1 dataset card.
