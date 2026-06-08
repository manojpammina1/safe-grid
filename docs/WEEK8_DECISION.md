# Week 8 decision record

**Status:** COMPLETE — champion: **lightgbm**
**Criterion:** Deep beats LightGBM iff pooled MAE improves >3% **and** DM+HLN p_adj<0.05 (BH).

## Results

| Model | Pooled test MAE (MWh) | vs LightGBM (>3% + DM) |
|-------|----------------------:|------------------------|
| **LightGBM** | **571.5** | baseline |
| N-HiTS (5-seed mean) | 2228.4 | does_not_beat |
| Chronos zero-shot | 20215.9 | does_not_beat |

## Statistical tests (DM+HLN h=24, absolute loss)

{
  "note": "DM+HLN skipped (use saved MAE; re-run with --run-dm for full test)"
}

## Verdict

**Champion:** lightgbm

Full JSON: `outputs/week8_decision/week8_decision.json`

**Signed off by:** Week 8 automated pipeline  
**Date:** 2026-06-07
