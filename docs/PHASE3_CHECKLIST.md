# Phase 3 — Federated learning checklist

**Model:** `FedResidualMLP` — `demand_forecast + MLP(features)`  
**Centralized champion (non-FL):** LightGBM (`eia930_lightgbm`)  
**Data:** `data/processed/eia930_featured.parquet` (20 BAs)  
**Sign-off date:** 2026-06-04

## 3.1 Dependencies

- [x] `pip install -e ".[fl,ml]"` — Flower + PyTorch
- [x] Verify: `python -c "import flwr; import torch; print(flwr.__version__)"`

## 3.2 Core implementation

- [x] `safegrid/models/fed_residual_mlp.py`
- [x] Per-BA partitions — `safegrid/federated/partitions.py`
- [x] Forecast-safe feature list — `safegrid/federated/features.py`
- [x] Flower `NumPyClient` — `safegrid/federated/flower_client.py`
- [x] In-process FedAvg/FedProx/Ditto loop — `safegrid/federated/loop.py`
- [x] FL runner + metrics — `safegrid/federated/runner.py`, `metrics_fl.py`
- [x] Multiseed FL — `safegrid/federated/multiseed.py`, `scripts/run_fl_multiseed.py`
- [x] Hydra configs + `scripts/run_fl.py`
- [x] `make.ps1 fl-smoke` / `fl` / `phase3-complete` / `fl-compare`

## 3.3 Strategies & participation (seed 0, 20 BAs, 10 rounds)

| Strategy | Participation | Pooled test MAE (MWh) | Source |
|----------|---------------|----------------------|--------|
| FedAvg | 20/20 | **751.7** | `eia930_fl_mlp_fedavg` |
| FedProx (μ=0.1) | 20/20 | 752.5 | `eia930_fl_mlp_fedprox` |
| FedAdam* | 20/20 | 751.7 | `eia930_fl_mlp_fedadam` |
| Ditto | 20/20 | 605.1 | `eia930_fl_mlp_ditto` |
| FedAvg | 10/20 | 746.7 | `eia930_fl_mlp_fedavg_half` |
| FedAvg 5-seed | 20/20 | **761.1 ± 18.0** | `eia930_fl_mlp_fedavg_multiseed` |

\*FedAdam uses in-process FedAvg-weighted aggregate (`fedadam_note` in metrics).

**Neural baselines (seed 0, same features):** Local MLP 602.1 | Centralized MLP 743.8 | **LightGBM 269.7** (Phase 2 champion).

**Fairness (FedAvg full):** `frac_clients_beat_local` = 0.30 | worst BA = PJM (~2867 MWh MAE).

## 3.4 Metrics (logged from smoke onward)

- [x] Pooled MAE / RMSE / R²
- [x] Per-BA MAE
- [x] Worst-client MAE
- [x] Fraction of clients beating local-only
- [x] Parameter bytes per round (~30 KB)
- [x] Train time per round
- [x] Clients sampled per round
- [x] Non-IID train demand table (`non_iid_train_demand.csv`)

## 3.5 Commands

```powershell
.\make.ps1 test
.\make.ps1 fl-smoke
.\make.ps1 fl
.\make.ps1 phase3-complete   # strategies + half + multiseed + table
.\make.ps1 fl-compare
```

## 3.6 Comparison artifact

- [x] `outputs/eia930_fl_comparison/fl_comparison_table.json`
- [x] `outputs/eia930_fl_comparison/fl_comparison_table.md`

## 3.7 Deferred (Phase 4+)

- DP-FedAvg / ε sweep — **done in Phase 4**
- Gradient compression / top-k — **done in Phase 5**
- ERCOT cross-silo
- CGA architecture
- True FedAdam server (Flower Ray)
- FL horizons h+1 / h+24 (direct multi-output)

## Phase 3 sign-off

**Status: COMPLETE**

| Gate | Evidence |
|------|----------|
| 2-BA smoke | `outputs/eia930_fl_mlp_smoke/fl_metrics.json` |
| 20-BA FedAvg + local/centralized | `outputs/eia930_fl_mlp_fedavg/fl_metrics.json` |
| Strategy sweep | `fedprox`, `fedadam`, `ditto`, `fedavg_half` outputs |
| 5-seed FedAvg | `outputs/eia930_fl_mlp_fedavg_multiseed/fl_metrics_multiseed.json` |
| Comparison table | `outputs/eia930_fl_comparison/` |
| Tests | `tests/test_fed_residual_mlp.py`, `test_fl_partitions.py`, `test_fl_smoke.py` |
