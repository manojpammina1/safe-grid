# Appendix — Univariate deep baselines (Week 8)

**Status:** Reported for completeness only — **not part of the headline comparison.**

These models were included as a gate check: *did any off-the-shelf deep forecaster beat centralized LightGBM under the fair day-ahead protocol?* Nothing did. They are **not competitive** on multi-BA day-ahead load forecasting and are **not** a contribution of this project.

## Fair rolling h=24 results (2026-06-07)

| Model | Pooled test MAE (MWh) | vs seasonal naive (1,937) | vs LightGBM (571.5) |
|-------|----------------------:|--------------------------:|--------------------:|
| N-HiTS (5-seed mean ± std) | **2,228.4 ± 25.7** | worse | ~4× worse |
| Chronos zero-shot (`amazon/chronos-t5-small`) | **20,215.9** | much worse | ~35× worse |

**Artifacts:** `results/phase2/nhits_metrics_multiseed.json`, `results/phase2/chronos_metrics_seed0.json`

## Why these numbers are not headline claims

1. **N-HiTS** uses exogenous features but struggles on 20 heterogeneous BAs with daily refit and h=24 rolling origin — far above naive and LightGBM.
2. **Chronos** is **univariate** (no weather, calendar, or `demand_forecast` exog). Under day-ahead rules it cannot use the feature set that makes LightGBM strong. The 20,216 MWh MAE indicates the model is **not calibrated for this task**, not a fair “deep learning vs trees” comparison.
3. Neither model beats **seasonal naive 168h (1,937 MWh)**. A reviewer would correctly treat sub-naive scores as **broken or mismatched evaluation**, not “deep learning is slightly worse.”

## How we use them in the paper

- **Do not claim:** “We fairly beat deep learning.”
- **Do claim:** “Off-the-shelf N-HiTS and Chronos were not competitive on this multi-BA day-ahead task; LightGBM and personalized FL remain the accuracy story.”
- **Optional one-liner in methods:** “Deep baselines (appendix) failed the >3% improvement gate vs LightGBM.”

## Reproduce (optional)

```powershell
python scripts/run_experiment.py --config-name eia930_nhits_multiseed
python scripts/run_experiment.py --config-name eia930_chronos
```

Full Week 8 sign-off (headline only): [WEEK8_DECISION.md](WEEK8_DECISION.md)
