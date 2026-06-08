# Week 8 decision record

**Status:** COMPLETE — headline champion: **lightgbm**

**Gate:** Did any deep baseline beat LightGBM by >3% pooled MAE **and** DM+HLN p_adj<0.05 (BH)? **No.**

Deep models (N-HiTS, Chronos) are **appendix-only** — see [WEEK8_APPENDIX_DEEP_BASELINES.md](WEEK8_APPENDIX_DEEP_BASELINES.md).

## Headline result

| Model | Pooled test MAE (MWh) | Role |
|-------|----------------------:|------|
| **LightGBM** | **571.5** | Week 8 champion |

Improvement threshold (>3% vs LightGBM): **554.3 MWh**

## Statistical significance

DM+HLN not required: N-HiTS MAE (2228.4) exceeds the >3% improvement threshold (554.3) by 4.0×; Chronos similarly excluded.

The improvement clause **fails before significance testing**: appendix deep models are 4–35× above the MAE threshold, so pairwise DM tests are **not required** for sign-off.

## Appendix (not headline)

| Model | Pooled test MAE (MWh) | vs LightGBM |
|-------|----------------------:|-------------|
| N-HiTS (5-seed mean) | 2228.4 | does_not_beat |
| Chronos zero-shot | 20215.9 | does_not_beat |

Details: [WEEK8_APPENDIX_DEEP_BASELINES.md](WEEK8_APPENDIX_DEEP_BASELINES.md)

Full JSON: `outputs/week8_decision/week8_decision.json`

**Signed off by:** Week 8 automated pipeline  
**Date:** 2026-06-08
