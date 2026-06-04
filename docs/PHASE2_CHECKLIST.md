# Phase 2 — Baselines & evaluation checklist

**Target:** Weeks 6–8 (IEEE TSG plan)  
**Data:** `data/processed/eia930_featured.parquet`  
**Sign-off date:** 2026-06-04

## 2.1 Core baselines (12-month holdout)

- [x] Seasonal naive 168h — `eia930_naive` / multiseed
- [x] Same-hour yesterday — `eia930_same_hour_yesterday`
- [x] EIA day-ahead — `eia930_day_ahead` / multiseed
- [x] LightGBM quantile (500 trees) — `eia930_lightgbm` / multiseed
- [ ] Per-BA ETS — `eia930_ets` (optional / experimental)
- [ ] TFT — deferred (stub `safegrid/models/tft.py`)
- [ ] Chronos zero-shot — deferred (stub)
- [ ] N-HiTS smoke — `eia930_nhits_smoke` (optional: `pip install -e ".[ml]"`)

## 2.2 Evaluation protocol

- [x] Locked splits (train ≤ 2023-06-30, val ≤ 2023-12-31, test ≥ 2024-01-01)
- [x] 5-seed multiseed harness
- [x] Pooled + per-BA metrics — `outputs/eia930_baseline_comparison/`
- [x] DM+HLN (h=24) + Benjamini–Hochberg FDR
- [x] Bootstrap MAE CI (200 resamples, subsampled errors)
- [x] Horizons h+1, h+24 — `baseline_comparison.json` → `horizons`
- [x] Rolling-origin CV (6×30d, 14d val) — `outputs/eia930_rolling_cv/`

## 2.3 Infrastructure

- [x] CUDA in `.venv` — `.\make.ps1 check-cuda`
- [x] File logs + run manifests per experiment
- [x] Naming convention — [EXPERIMENT_NAMING.md](EXPERIMENT_NAMING.md)

## Commands

```powershell
.\make.ps1 check-cuda
.\make.ps1 phase2-eval
.\make.ps1 rolling-cv
python scripts/run_experiment.py --config-name eia930_lightgbm_multiseed
python scripts/run_phase2_complete.py   # all of the above + optional NHITS
```

## Phase 2 sign-off

**Status: PARTIAL** — core tree baselines + eval protocol complete; **Week-8 deep baseline decision pending** (see [WEEK8_DECISION.md](WEEK8_DECISION.md)).

| Gate | Evidence |
|------|----------|
| Best tree baseline | LightGBM MAE **~270** MWh (pooled 2024 test) |
| Same-hour yesterday | MAE **~1,083** MWh |
| Statistical tests | DM+HLN + BH in `baseline_comparison.json` |
| CV stability | LightGBM pooled CV MAE **~293** — `rolling_cv_summary.json` |

**Deferred to later:** TFT, Chronos, ETS tuning, LightGBM HPO, NHITS full run.

**Next:** Phase 3 federated learning (Flower).
