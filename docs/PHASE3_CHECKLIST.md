# Phase 3 — Federated learning checklist

**Model:** `FedResidualMLP` — `demand_forecast + MLP(norm_features)` with per-BA `ResidualScaler`  
**Centralized champion (non-FL):** LightGBM (`eia930_lightgbm`)  
**Data:** `data/processed/eia930_featured.parquet` (20 BAs)  
**Sign-off date:** 2026-06-04 — **COMPLETE** (normalization + hyperparameter retune)

## 3.1 Dependencies

- [x] `pip install -e ".[fl,ml]"` — Flower + PyTorch
- [x] Verify: `python -c "import flwr; import torch; print(flwr.__version__)"`

## 3.2 Core implementation

- [x] `safegrid/models/fed_residual_mlp.py`
- [x] Per-BA partitions + **`safegrid/federated/scaling.py`**
- [x] Forecast-safe feature list — `safegrid/federated/features.py`
- [x] Flower `NumPyClient` — `safegrid/federated/flower_client.py`
- [x] In-process FedAvg/FedProx/Ditto loop — `safegrid/federated/loop.py`
- [x] FL runner + metrics — `safegrid/federated/runner.py`, `metrics_fl.py`
- [x] Tuned defaults — `configs/experiments/eia930_fl_mlp_tuned.yaml` (`lr=0.01`, `local_epochs=3`)
- [x] Hyperparameter grid — `scripts/tune_fl_hparams.py`, `outputs/fl_hparam_tune/grid_results.json`

## 3.3 Strategies (seed 0, 20 BAs, normalized, tuned)

| Strategy | Participation | Pooled test MAE (MWh) | Source |
|----------|---------------|----------------------|--------|
| **Ditto** | 20/20 | **524.0** | `eia930_fl_mlp_ditto` |
| Local MLP | 20/20 | 527.1 | `eia930_fl_mlp_fedavg` |
| FedAvg | 20/20 | 910.6 | `eia930_fl_mlp_fedavg` |
| FedAvg half | 10/20 | 951.0 | `eia930_fl_mlp_fedavg_half` |
| FedProx | 20/20 | 994.6 | `eia930_fl_mlp_fedprox` |
| FedAdam* | 20/20 | 910.6 | `eia930_fl_mlp_fedadam` |
| Centralized MLP | pooled | 824.5 | `eia930_fl_mlp_fedavg` |
| **LightGBM** | n/a | **269.7** | Phase 2 champion |

\*FedAdam uses in-process FedAvg-weighted aggregate.

**Fairness (FedAvg):** `frac_clients_beat_local` = **0.40** | worst BA ≈ 7057 MWh (SWPP).

**Interpretation:** Per-BA normalization fixed local training (602→527 MWh). Ditto and local beat FedAvg; pooling/aggregation still struggles on heterogeneous BAs — valid frontier-study finding.

## 3.4 Commands

```powershell
.\make.ps1 test
.\make.ps1 fl-smoke
.\make.ps1 fl
.\make.ps1 phase3-complete
.\make.ps1 fl-compare
python scripts/tune_fl_hparams.py   # optional re-tune
```

## 3.5 Sign-off

| Gate | Evidence |
|------|----------|
| Normalization + tune | `outputs/fl_hparam_tune/grid_results.json` |
| 20-BA FedAvg + regimes | `outputs/eia930_fl_mlp_fedavg/fl_metrics.json` |
| Strategy sweep | `fedprox`, `fedadam`, `ditto`, `fedavg_half` outputs |
| Comparison table | `outputs/eia930_fl_comparison/fl_comparison_table.md` |

**Status: COMPLETE**
