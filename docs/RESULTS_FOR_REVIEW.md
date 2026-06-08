# SAFE-GRID — Results for professor review

**Branch:** `1.0.0` · **Dataset:** EIA-930 (20 BAs) · **Test:** 2024 holdout  
**Protocol:** Fair **day-ahead** task — [FORECAST_TASK.md](FORECAST_TASK.md) (2026-06-05)

Full artifacts: [`results/REVIEW_SUMMARY.md`](../results/REVIEW_SUMMARY.md)

---

## Executive summary

| Phase | Status | Headline result (fair day-ahead MAE) |
|-------|--------|--------------------------------------|
| 2 — Baselines | Complete | **LightGBM 571 MWh** — beats EIA day-ahead **765 MWh** |
| 3 — Federated FL | Complete | **Local MLP 548 MWh** ≈ Ditto **561** — both beat LightGBM |
| 4 — DP-FedAvg | Prior run | Client-level DP not usable at target ε |
| 5 — Compression | Prior run | Top-k 10% ~90% comm savings |
| Week 8 deep | Complete | **LightGBM champion** — N-HiTS 2,228 · Chronos 20,216 MWh |

**Important:** Earlier LightGBM **270 MWh** used `demand_lag_1` (1-hour peek). That result is **withdrawn**.

---

## Phase 2 — Fair day-ahead baselines

| Model | Pooled test MAE (MWh) |
|-------|----------------------:|
| **LightGBM** | **571.5** (5-seed mean **572.0 ± 1.0**) |
| EIA day-ahead | **764.9** |
| Same-hour yesterday | 1,083.4 |
| Seasonal naive 168h | 1,936.7 |

LightGBM improves ~**25%** over the official EIA day-ahead forecast under identical information rules.

Source: `outputs/eia930_baseline_comparison/baseline_comparison.json`

---

## Phase 3 — Federated learning (fair features)

| Method | Pooled MAE (MWh) |
|--------|-----------------:|
| **Local MLP** | **548.4** |
| Ditto FL | 560.5 |
| LightGBM (centralized) | 571.5 |
| FedAvg | 805.9 |
| FedProx | 827.7 |
| Centralized MLP | 872.4 |

With fair features, **local/Ditto FL slightly beat centralized LightGBM** — a credible result on heterogeneous BAs.

See [`results/phase3/fl_comparison_table.md`](../results/phase3/fl_comparison_table.md).

---

## Phase 2 — Week 8 deep baselines (fair rolling h=24)

| Model | Pooled test MAE (MWh) | vs LightGBM (>3% + DM) |
|-------|----------------------:|------------------------|
| **LightGBM** | **571.5** | baseline (champion) |
| N-HiTS (5-seed mean) | 2,228.4 ± 25.7 | does_not_beat |
| Chronos zero-shot | 20,215.9 | does_not_beat |

Deep models do not beat centralized LightGBM under fair day-ahead rules. Full record: [WEEK8_DECISION.md](WEEK8_DECISION.md) · `results/phase2/week8_decision.json`

---

## Reproduce

```powershell
pip install -e ".[fl,ml,privacy]"
.\make.ps1 build-data -DataConfig eia930_featured
.\make.ps1 phase2-eval
.\make.ps1 week8-complete
.\make.ps1 phase3-complete
python scripts/export_results_for_review.py
```

---

## Related docs

- [`docs/FORECAST_TASK.md`](FORECAST_TASK.md) — locked task definition
- [`docs/PHASE2_CHECKLIST.md`](PHASE2_CHECKLIST.md)
- [`docs/PHASE3_CHECKLIST.md`](PHASE3_CHECKLIST.md)
- [`docs/WEEK8_DECISION.md`](WEEK8_DECISION.md)
