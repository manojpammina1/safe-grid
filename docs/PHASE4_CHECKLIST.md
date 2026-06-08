# Phase 4 — Differential privacy checklist

**Sign-off date:** 2026-06-08 — **COMPLETE** (fair day-ahead task, 20 BA FedAvg, 10 rounds)

## Results (seed 0, fair FL features)

| Label | Target ε | Pooled MAE (MWh) | vs no-DP (806) |
|-------|----------|------------------|----------------|
| no_dp | — | **806** | — |
| eps_8p0 | 8.0 | 6,208 | unusable |
| eps_4p0 | 4.0 | 62,131 | unusable |
| eps_2p0 | 2.0 | 451,260 | unusable |
| eps_1p0 | 1.0 | 4,312,116 | unusable |
| eps_0p5 | 0.5 | 38,379,395 | unusable |

**Artifact:** `outputs/eia930_dp_fedavg_sweep/dp_epsilon_frontier.json` · `results/phase4/dp_epsilon_frontier.json`

**Finding:** Client-level DP yields no usable ε at 20 clients on the honest day-ahead task (no-DP FedAvg 806 MWh; ε≤8 unusable).

**Privacy story (Option A — locked):** Formal client-level DP is impractical here. The **practical privacy win** is **Ditto FL (560 MWh)** matching centralized LightGBM (571 MWh) **without sharing raw data**. Report DP as an honest negative; lead with federation + personalization.

## Commands

```powershell
.\make.ps1 dp-sweep
.\make.ps1 phase4-complete
python scripts/export_results_for_review.py
```

**Status: COMPLETE**
