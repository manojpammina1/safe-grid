# SAFE-GRID — Results bundle for review

Curated metrics from Phases 2–5 (EIA-930, 20 balancing authorities, 2024 test holdout).
Regenerate: `python scripts/export_results_for_review.py`

## Phase 2 — Centralized baselines

| Model | Pooled test MAE (MWh) | File |
|-------|----------------------:|------|
| **LightGBM (champion)** | **571.5** | `phase2/lightgbm_metrics_seed0.json` |
| N-HiTS (appendix) | 2228.4 ± 25.7 | `phase2/nhits_metrics_multiseed.json` |
| Chronos (appendix) | 20215.9 | `phase2/chronos_metrics_seed0.json` |

**Week 8 champion:** lightgbm — criterion: >3% MAE improvement vs LightGBM AND DM+HLN p_adj<0.05 (BH)

## Phase 3 — Federated learning

# EIA-930 forecast comparison (Phase 2 baselines vs Phase 3 FL)

| Method | Participation | Pooled MAE (MWh) | Worst BA MAE | frac beat local |
|--------|---------------|------------------|--------------|-----------------|
| Local MLP | 20/20 | 557.7 ± 11.5 | — | — |
| FL ditto (5-seed) | 20/20 | 567.2 ± 14.8 | — | — |
| LightGBM (centralized champion) | n/a | 571.5 | — | — |
| EIA day-ahead | n/a | 764.9 | — | — |
| FL fedavg (5-seed) | 20/20 | 808.8 ± 35.3 | — | — |
| FL fedavg (50% participation) | 10/20 | 824.4 | 4793 | — |
| FL fedprox | 20/20 | 827.7 | 4853 | — |
| Centralized MLP | pooled | 872.4 | — | — |
| Same-hour yesterday | n/a | 1083.4 | — | — |
| Seasonal naive 168h | n/a | 1936.7 | — | — |

## Phase 4 — DP-FedAvg ε frontier

| ε | Pooled MAE (MWh) |
|---|----------------:|
| 8.0 | 6,208 |
| 4.0 | 62,131 |
| 2.0 | 451,260 |
| 1.0 | 4,312,116 |
| 0.5 | 38,379,395 |
| ∞ | 806 |

## Phase 5 — Communication compression

| Method | MAE (MWh) | Comm savings % |
|--------|----------:|---------------:|
| topk:0.1 | 774 | 90.0 |
| quantize:8 | 947 | 87.3 |
| topk:0.25 | 827 | 75.0 |
| magnitude:0.5 | 879 | 50.0 |
| magnitude:0.1 | 937 | 10.0 |
| none | 911 | 0.0 |

## Phase 6 — Explainability & economic value

- **MAE improvement vs EIA day-ahead:** 25.3%
- **Annualized value @ $45/MWh:** $1,508,742,945
- **Top SHAP feature:** demand_forecast

See `phase6/economic_value.md` and `phase6/shap_feature_ranking.csv`.

## Key findings

1. **Fair day-ahead protocol** — no `demand_lag_1`; see `docs/FORECAST_TASK.md`.
2. **LightGBM (571 MWh)** beats **EIA day-ahead (765 MWh)** by ~25% (DM p≈0, BH passes).
3. **Ditto FL (567 MWh ± 15)** matches LightGBM; **Local MLP (558 MWh ± 12)** best overall.
4. **FedAvg (~809 MWh ± 35)** underperforms local on heterogeneous BAs — personalization matters.
5. **Deep baselines (appendix):** N-HiTS/Chronos did not beat LightGBM; not headline claims.
6. Prior LightGBM **270 MWh** result withdrawn (1-hour peek leak).

## Reproduce

```powershell
pip install -e ".[fl,ml,privacy]"
.\make.ps1 build-data    # needs data/processed/eia930_featured.parquet
.\make.ps1 phase3-complete
.\make.ps1 dp-sweep
.\make.ps1 compression-sweep
```
