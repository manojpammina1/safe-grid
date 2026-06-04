# Week 8 decision record

**Status:** PENDING — N-HiTS full run + Chronos zero-shot not yet executed  
**Criterion:** Deep beats LightGBM iff pooled MAE improves >3% **and** DM+HLN p<0.05 (BH).

## Evidence after normalization + FL retune (2026-06-04)

| Model | Pooled test MAE (MWh) |
|-------|----------------------:|
| **LightGBM** | **270** |
| Ditto FL | 524 |
| Local MLP | 527 |
| FedAvg FL | 911 |
| Centralized MLP | 825 |

## Hyperparameter tuning

Best grid candidate: `lr=0.01`, `local_epochs=3`, `num_rounds=10`  
See `outputs/fl_hparam_tune/grid_results.json`.

## Verdict

**Provisional:** LightGBM remains champion. Week-8 formal sign-off blocked on N-HiTS (20 BA, 5-seed) + Chronos zero-shot runs.

**Signed off by:** ___  
**Date:** ___
