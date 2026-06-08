# Phase 2 — Baselines & evaluation checklist

**Target:** Weeks 6–8 (IEEE TSG plan)  
**Data:** `data/processed/eia930_featured.parquet`  
**Protocol:** [FORECAST_TASK.md](FORECAST_TASK.md) — day-ahead h=24, no features <24h old  
**Sign-off date:** 2026-06-05 (fair protocol)

## 2.1 Core baselines (12-month holdout)

- [x] Seasonal naive 168h — `eia930_naive` / multiseed
- [x] Same-hour yesterday — `eia930_same_hour_yesterday`
- [x] EIA day-ahead — `eia930_day_ahead` / multiseed
- [x] LightGBM quantile (500 trees, **fair features**) — `eia930_lightgbm` / multiseed
- [ ] Per-BA ETS — `eia930_ets` (optional / experimental)
- [ ] TFT — deferred (stub `safegrid/models/tft.py`)
- [x] Chronos zero-shot — fair rolling h=24, MAE **20,216** MWh
- [x] N-HiTS (20 BA, 5-seed) — fair rolling h=24, MAE **2,228 ± 26** MWh
- [x] N-HiTS smoke — `eia930_nhits_smoke`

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
- [x] Fair task config — `configs/forecast_task.yaml`

## Commands

```powershell
.\make.ps1 build-data -DataConfig eia930_featured
.\make.ps1 phase2-eval
.\make.ps1 week8-complete
```

## Phase 2 sign-off

**Status: COMPLETE** — Week 8 signed off; LightGBM champion.

| Gate | Evidence |
|------|----------|
| Task definition | `configs/forecast_task.yaml` — no features < 24h old |
| LightGBM (fair) | MAE **571.5** MWh (was 270 with leak) |
| EIA day-ahead yardstick | MAE **764.9** MWh |
| LightGBM vs EIA | **~25% MAE improvement** (DM p=0) |
| Same-hour yesterday | MAE **1,083** MWh |
| Week 8 deep | N-HiTS **2,228** · Chronos **20,216** MWh — LightGBM wins |

**Deferred:** TFT, ETS tuning, LightGBM HPO.
