# Day-ahead forecast task (locked protocol)

**Status:** Active as of 2026-06-05 — supersedes the prior one-hour-ahead evaluation.

All models (LightGBM, N-HiTS, Chronos, FL MLP) must read **`configs/forecast_task.yaml`**.

## Task

Standing at the **end of day D**, predict all **24 hours of day D+1** (day-ahead).

At forecast time the newest legitimate demand observation is **≥ 24 hours old**.

## Allowed inputs

- Calendar / weather: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`, `is_weekend`, `is_holiday`, `temp_f`, `hdh`, `cdh`, `temp_lag_24`
- Demand lags **≥ 24h**: `demand_lag_24`, `demand_lag_48`, `demand_lag_168`, `demand_same_hour_last_week`
- Official utility forecast: **`demand_forecast`** (EIA day-ahead; given to all models)

## Banned inputs (near-term leak)

- `demand_lag_1`
- `demand_roll_mean_24`, `demand_roll_max_24`
- `temp_lag_1`

## Horizons (diagnostic)

The **`pooled_test`** block is the primary headline metric: each test row predicts demand at that hour using fair day-ahead features (including aligned `demand_forecast`).

The **`horizons`** block (h+1, h+24) uses direct-step evaluation: features at time *t* predict demand at *t+h*. For tabular models, exogenous inputs (especially `demand_forecast`) are aligned to *t*, not the target hour — so horizon MAE is **not comparable** to pooled and will typically be higher. Use pooled MAE for paper tables.

## Model-specific notes

| Model | Evaluation |
|-------|------------|
| **LightGBM** | Per-hour tabular predict with allowed features only |
| **N-HiTS** | Rolling origin: refit (or update) daily, **h=24**, exog via `futr_exog_list` |
| **Chronos** | Rolling origin: refresh context with **actual** demand each day, **h=24** only (univariate — no exog; documented limitation) |
| **FL MLP** | Residual on `demand_forecast` using allowed exog only |

## Prior results invalidated

The earlier LightGBM MAE **~270 MWh** (R² ≈ 0.999) used `demand_lag_1` and measured near **one-hour-ahead** accuracy, not day-ahead. N-HiTS/Chronos numbers from the old protocol used flat-fill / autoregressive roll-forward and are **not comparable**.

Re-run after this fix:

```powershell
.\make.ps1 build-data
.\make.ps1 phase2-eval
.\make.ps1 week8-complete
.\make.ps1 phase3-complete
python scripts/export_results_for_review.py
```

Code entry point: `safegrid/config/forecast_task.py`
