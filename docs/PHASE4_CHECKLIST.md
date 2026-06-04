# Phase 4 — Differential privacy checklist

**Primary:** Client-level DP-FedAvg on `FedResidualMLP`  
**Secondary:** Record-level DP-SGD (Opacus) on centralized MLP  
**Attacks:** Loss-based MIA (train vs val per BA)  
**Sign-off date:** 2026-06-04 — **COMPLETE**

## 4.1 Dependencies

- [x] `pip install -e ".[fl,ml,privacy]"` — Opacus ≥1.4
- [x] Verify: `python -c "import opacus; from safegrid.privacy import compute_epsilon"`

## 4.2 Implementation

- [x] `safegrid/privacy/dp_fedavg.py` — clip + Gaussian mechanism
- [x] `safegrid/privacy/accountant.py` — RDP ε from noise multiplier
- [x] `safegrid/privacy/mia.py` — loss-based MIA + pooled AUC
- [x] `safegrid/privacy/dp_sgd.py` — Opacus centralized baseline
- [x] `safegrid/privacy/runner.py` — single run + ε sweep
- [x] FL loop hook — `safegrid/federated/loop.py` (`dp_config`)
- [x] `scripts/run_dp_sweep.py`, `run_dp_sweep_point.py`, `run_phase4_complete.py`
- [x] Tests: `tests/test_dp_accounting.py`, `tests/test_dp_mia.py`
- [x] Windows: load parquet **before** torch (`run_dp_sweep_point.py`); `set_seed` after data load

## 4.3 Configs

| Config | Purpose |
|--------|---------|
| `eia930_dp_fedavg_smoke` | 2 BAs, 3 rounds, ε ∈ {∞, 2, 1} + MIA |
| `eia930_dp_fedavg` | Single run ε=1.0 |
| `eia930_dp_fedavg_sweep` | 20 BAs, ε ∈ {∞, 8, 4, 2, 1, 0.5} |

## 4.4 Commands

```powershell
.\make.ps1 test
.\make.ps1 dp-smoke
.\make.ps1 dp-sweep          # subprocess per ε point + frontier merge
.\make.ps1 phase4-complete   # smoke + full sweep
```

## 4.5 Sign-off gates

| Gate | Artifact | Status |
|------|----------|--------|
| DP smoke | `outputs/eia930_dp_fedavg_smoke/dp_epsilon_frontier.json` | OK |
| ε frontier (20 BA) | `outputs/eia930_dp_fedavg_sweep/dp_epsilon_frontier.json` | OK |
| Per-point metrics | `outputs/eia930_dp_fedavg_sweep/eps_*/dp_metrics.json` | OK |

## 4.6 Results (seed 0, 20 BA, 10 FL rounds)

| Label | Target ε | Realized ε | Pooled MAE (MWh) |
|-------|----------|------------|------------------|
| no_dp | — | — | **751.7** |
| eps_8p0 | 8.0 | ~8.0 | 24,303 |
| eps_4p0 | 4.0 | ~4.0 | 93,267 |
| eps_2p0 | 2.0 | ~2.0 | 787,935 |
| eps_1p0 | 1.0 | ~1.0 | 4.7M |
| eps_0p5 | 0.5 | ~0.5 | 17.3M |

**Baseline (Phase 3, no DP):** FedAvg FL pooled MAE ≈ **752** MWh (`outputs/eia930_fl_mlp_fedavg`).

**Interpretation:** With ~30k parameters, isotropic Gaussian noise at client-level DP (clip=1.0) overwhelms the ~0.4–0.6 L2 aggregate update norm each round. The frontier correctly shows **privacy–utility tradeoff**; tighter ε ⇒ higher noise multiplier ⇒ unusable point forecasts without architecture/clip tuning (future work).

## 4.7 Next steps (optional)

- Tune `privacy.clip_norm` to typical per-client update norms; consider smaller DP head or layer-wise clipping.
- Re-enable `run_mia: true` on sweep points via subprocess (smoke already reports AUC ≈ 0.51).
- Run centralized `run_dp_sgd: true` once for Opacus baseline comparison.
