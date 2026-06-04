# Phase 4 — Differential privacy checklist

**Sign-off date:** 2026-06-04 — **COMPLETE** (re-run on normalized+tuned FL)

## Results (20 BA, tuned FedAvg, seed 0)

| Label | Target ε | Pooled MAE (MWh) | vs no-DP (911) |
|-------|----------|------------------|----------------|
| no_dp | — | **911** | — |
| eps_8p0 | 8.0 | 5,696 | unusable |
| eps_4p0 | 4.0 | 97,638 | unusable |
| eps_2p0 | 2.0 | 884k | unusable |

**Artifact:** `outputs/eia930_dp_fedavg_sweep/dp_epsilon_frontier.json`

**Finding:** Client-level DP on ~30k-parameter MLP still yields no usable ε point at 20 clients; record-level DP-SGD (Opacus) or smaller DP surface recommended for Paper 2 / ablation.

## Commands

```powershell
.\make.ps1 dp-sweep
.\make.ps1 phase4-complete
```

**Status: COMPLETE** (frontier documented; negative utility result is publishable)
