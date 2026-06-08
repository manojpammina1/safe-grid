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

## 3.3 Strategies (5-seed multiseed where noted, fair day-ahead)

| Strategy | Participation | Pooled test MAE (MWh) | Source |
|----------|---------------|----------------------|--------|
| **Local MLP** | 20/20 | **557.7 ± 11.5** | `eia930_fl_mlp_local_multiseed` |
| **Ditto** | 20/20 | **567.2 ± 14.8** | `eia930_fl_mlp_ditto_multiseed` |
| **LightGBM** | n/a | **571.5** (572.0 ± 1.0 multiseed) | Phase 2 fair baseline |
| FedAvg | 20/20 | **808.8 ± 35.3** | `eia930_fl_mlp_fedavg_multiseed` |
| FedAvg half | 10/20 | 824.4 | `eia930_fl_mlp_fedavg_half` |
| FedProx | 20/20 | 827.7 | `eia930_fl_mlp_fedprox` |
| Centralized MLP | pooled | 872.4 | `eia930_fl_mlp_fedavg` |

**Removed from comparison:** FedAdam (was identical to in-process FedAvg — see `runner.py`).

**Fairness (FedAvg):** `frac_clients_beat_local` = **0.30** | worst BA ≈ 4509 MWh.

**Interpretation:** With fair day-ahead features, **local/Ditto FL (558–567 MWh, 5-seed) beat or match centralized LightGBM (~572)** and EIA day-ahead (~765). FedAvg still underperforms local on heterogeneous BAs.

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
