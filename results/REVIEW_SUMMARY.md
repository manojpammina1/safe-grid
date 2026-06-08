# SAFE-GRID — Results bundle for review

Curated metrics from Phases 2–5 (EIA-930, 20 balancing authorities, 2024 test holdout).
Regenerate: `python scripts/export_results_for_review.py`

## Phase 2 — Centralized baselines

| Model | Pooled test MAE (MWh) | File |
|-------|----------------------:|------|
| **LightGBM (champion)** | **571.5** | `phase2/lightgbm_metrics_seed0.json` |
| N-HiTS (5-seed mean) | 2228.4 ± 25.7 | `phase2/nhits_metrics_multiseed.json` |
| Chronos zero-shot | 20215.9 | `phase2/chronos_metrics_seed0.json` |

**Week 8 champion:** lightgbm — criterion: >3% MAE improvement vs LightGBM AND DM+HLN p_adj<0.05 (BH)

## Phase 3 — Federated learning

# EIA-930 forecast comparison (Phase 2 baselines vs Phase 3 FL)

| Method | Participation | Pooled MAE (MWh) | Worst BA MAE | frac beat local |
|--------|---------------|------------------|--------------|-----------------|
| Local MLP | 20/20 | 548.4 | — | — |
| FL ditto | 20/20 | 560.5 | 1729 | — |
| LightGBM (centralized champion) | n/a | 571.5 | — | — |
| EIA day-ahead | n/a | 764.9 | — | — |
| FL fedavg | 20/20 | 805.9 | 4509 | 30% |
| FL fedavg (50% participation) | 10/20 | 824.4 | 4793 | — |
| FL fedprox | 20/20 | 827.7 | 4853 | — |
| Centralized MLP | pooled | 872.4 | — | — |
| Same-hour yesterday | n/a | 1083.4 | — | — |
| Seasonal naive 168h | n/a | 1936.7 | — | — |

## Phase 4 — DP-FedAvg ε frontier

| ε | Pooled MAE (MWh) |
|---|----------------:|
| 8.0 | 5,696 |
| 4.0 | 97,638 |
| 2.0 | 883,664 |
| 1.0 | 7,165,774 |
| 0.5 | 54,352,965 |
| ∞ | 911 |

## Phase 5 — Communication compression

| Method | MAE (MWh) | Comm savings % |
|--------|----------:|---------------:|
| topk:0.1 | 774 | 90.0 |
| quantize:8 | 947 | 87.3 |
| topk:0.25 | 827 | 75.0 |
| magnitude:0.5 | 879 | 50.0 |
| magnitude:0.1 | 937 | 10.0 |
| none | 911 | 0.0 |

## Key findings

1. **Fair day-ahead protocol** — no `demand_lag_1`; see `docs/FORECAST_TASK.md`.
2. **Local MLP (~548 MWh)** and **Ditto (~561 MWh)** beat **LightGBM (~572 MWh)** and **EIA day-ahead (~765 MWh)**.
3. **FedAvg (~806 MWh)** underperforms local on heterogeneous BAs.
4. Prior LightGBM **270 MWh** result withdrawn (1-hour peek leak).
5. **Top-k 10%** compression (Phase 5 prior run) cuts ~90% communication.

## Reproduce

```powershell
pip install -e ".[fl,ml,privacy]"
.\make.ps1 build-data    # needs data/processed/eia930_featured.parquet
.\make.ps1 phase3-complete
.\make.ps1 dp-sweep
.\make.ps1 compression-sweep
```
