# Autonomous Run Progress

**Started:** 2026-06-04 (user away ~8 hours)  
**Goal:** Maximize Phase 1–2 progress without blocking on user input.

---

## What was wrong when you left

The EIA **JSON API was down** (503/504/500). We switched to **PUDL/Zenodo bulk CSVs** (`source: bulk_csv`).

The partial `eia930_v1.parquet` had:
- **17/20 BAs** — wrong codes (`SO`→`SOCO`, `APS`→`AZPS`; `SPP` does not exist in EIA CSVs)
- **End date 2024-11-30** — Zenodo v11 archive has no December 2024 (not a bug)

---

## Fixes applied this session

| Item | Status |
|------|--------|
| Correct BA codes + bulk ranking from 2023 demand | Done |
| Chunked CSV reader (faster, less memory) | Done |
| `eia930_featured` pipeline (weather + lags + splits) | Done |
| NOAA join with cache + seasonal fallback | Done |
| EIA day-ahead baseline model | Done |
| Autonomous pipeline script | `scripts/autonomous_pipeline.ps1` |
| Config end date → `2024-11-30` | Done |

---

## Pipeline steps (running)

```powershell
.\make.ps1 autonomous
# or: .\scripts\autonomous_pipeline.ps1
```

1. `pytest` — **PASS**
2. `eia930_v1` bulk build — **PASS** (511,152 rows, 20 BAs, 0 gap flags, ~5s)
3. `eia930_featured` — **PASS** (499,138 rows with lags/features, ~6s)
4. Seasonal naive baseline — **PASS**
5. EIA day-ahead baseline — **PASS**
6. LightGBM (manual follow-up) — **PASS** (MAE 279 MWh pooled test)

Logs: `logs/autonomous_*.log`

---

## Baseline results (pooled test, 2024 holdout, seed 0)

| Model | MAE (MWh) | RMSE | R² | Conformal coverage |
|-------|-----------|------|-----|-------------------|
| Seasonal naive (168h) | 1,937 | 3,958 | 0.974 | 0.891 |
| EIA day-ahead | 765 | 1,464 | 0.996 | 0.901 |
| LightGBM (500 trees) | **279** | 785 | 0.999 | 0.895 |

Outputs:
- `outputs/eia930_naive/metrics_seed0.json`
- `outputs/eia930_day_ahead/metrics_seed0.json`
- `outputs/eia930_lightgbm/metrics_seed0.json`

---

## Check when you return

```powershell
# Pipeline status
Get-Content logs\autonomous_*.log -Tail 30

# Dataset stats
.\.venv\Scripts\python.exe -c "import pandas as pd; df=pd.read_parquet('data/processed/eia930_v1.parquet'); print(len(df), df.ba_id.nunique(), df.timestamp.min(), df.timestamp.max())"

# Baseline metrics
Get-Content outputs\eia930_naive\metrics_seed0.json
Get-Content outputs\eia930_day_ahead\metrics_seed0.json
```

---

## Realistic scope (honest)

| Phase | 8-hour autonomous target | Full spec |
|-------|--------------------------|-----------|
| **0** | Done (CI push + compute sign-off still manual) | Weeks 1–2 |
| **1** | EIA v1 + featured + NOAA skeleton | Weeks 3–5 |
| **2** | Naive + EIA day-ahead on real data | Weeks 6–8 |
| **3–7** | Stubs only — FL/DP/paper need **300–500 GPU-hours** | Weeks 9–20 |

Completing the **IEEE TSG paper** in one unattended session is not feasible. This run targets **Phase 1 acceptance** + **first real-data baselines**.

---

## Your manual items (still needed)

- [ ] Check `docs/COMPUTE_BUDGET.md` confirmation box
- [ ] Push to GitHub → verify CI green
- [ ] Review `data/processed/eia930_v1_validation.json` gap flags
- [ ] Approve GPU budget before Phase 2 deep models (LightGBM HPO, TFT, etc.)

---

## Next commands after pipeline succeeds

```powershell
# Full naive multiseed on EIA (optional)
.\.venv\Scripts\python.exe scripts/run_experiment.py --config-name eia930_naive experiment.seeds=[0,1,2,3,4] output_dir=outputs/eia930_naive_multiseed

# Re-build featured without weather (faster debug)
.\.venv\Scripts\python.exe scripts/build_data.py --config-name eia930_featured join_weather=false
```

---

*This file is updated by the autonomous pipeline; check git diff for code changes.*
