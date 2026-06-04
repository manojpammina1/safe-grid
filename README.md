# Safe-Grid v2 — IEEE TSG Load Forecasting Research

Privacy-preserving federated electricity load forecasting across U.S. balancing authorities.  
**Core thesis:** accuracy, privacy, communication, and fairness trade-offs — benchmarked against modern point, probabilistic, and zero-shot baselines.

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

# v1 reference (preserved)
final_update_feder.ipynb   # Original TensorFlow notebook
dataset_alignment.py       # Victoria / Household / Panama loaders
data/aligned/              # Pre-aligned daily CSVs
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
python scripts/run_experiment.py --config-name reproduce experiment.seed=42
```

Or via CLI:

```bash
safegrid data --config sample_1mo
safegrid experiment --config reproduce
```

---

## v1 reproduction (legacy notebook)

The original federated framework (TensorFlow, Victoria/Household/Panama daily data) remains at the repo root. See the notebook section in git history or run:

```powershell
.\setup.ps1
jupyter notebook final_update_feder.ipynb
python _post_run_patch.py
```

---

## Timeline

20-week plan targeting **IEEE Transactions on Smart Grid**. Current phase: **0 (Infrastructure)**.

Deferred ideas → [paper2_ideas.md](paper2_ideas.md)

---

## License

Code: [Apache License 2.0](LICENSE). Dataset licenses documented per source in Phase 1 dataset card.
