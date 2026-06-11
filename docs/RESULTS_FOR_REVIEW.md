# SAFE-GRID — Results for professor review

**Branch:** `1.0.0` · **Dataset:** EIA-930 (20 BAs) · **Test:** 2024 holdout  
**Protocol:** Fair **day-ahead** task — [FORECAST_TASK.md](FORECAST_TASK.md) (2026-06-05)

Full artifacts: [`results/REVIEW_SUMMARY.md`](../results/REVIEW_SUMMARY.md)

---

## Executive summary

| Phase | Status | Headline result (fair day-ahead MAE) |
|-------|--------|--------------------------------------|
| 2 — Baselines | Complete | **LightGBM 571 MWh** beats EIA day-ahead **765 MWh** (~25%, DM p≈0) |
| 3 — Federated FL | Complete | **Ditto 561 MWh** matches LightGBM; **Local MLP 548** best overall |
| 4 — DP-FedAvg | Complete | Client-level DP unusable at ε≤8 (no-DP FedAvg 806 MWh) |
| 5 — Compression | Prior run | Top-k 10% ~90% comm savings |
| Week 8 gate | Complete | **No deep model beat LightGBM** — appendix only |

**Important:** Earlier LightGBM **270 MWh** used `demand_lag_1` (1-hour peek). That result is **withdrawn**.

**Paper story (supported by artifacts):** A feature-rich day-ahead model beats the operator's own forecast by ~25%; a privacy-preserving personalized federated model (Ditto) matches it without sharing raw data; naive FedAvg loses on heterogeneous BAs.

---

## Phase 2 — Fair day-ahead baselines (headline)

| Model | Pooled test MAE (MWh) |
|-------|----------------------:|
| **LightGBM** | **571.5** (5-seed mean **572.0 ± 1.0**) |
| EIA day-ahead | **764.9** |
| Same-hour yesterday | 1,083.4 |
| Seasonal naive 168h | 1,936.7 |

LightGBM improves ~**25%** over the official EIA day-ahead forecast. Statistical test: `day_ahead_vs_lightgbm` in `baseline_comparison.json` — DM p≈0, passes BH correction.

Source: `results/phase2/baseline_comparison.json`

**Horizon note:** Pooled MAE (571) is the primary day-ahead metric (features and `demand_forecast` aligned per forecast hour). The `horizons` block (h+1=602, h+24=1079) uses direct-step evaluation with exog at *t* predicting demand at *t+h* — diagnostic only, not comparable to pooled.

---

## Phase 3 — Federated learning (fair features)

| Method | Pooled MAE (MWh) |
|--------|-----------------:|
| **Local MLP (5-seed)** | **557.7 ± 11.5** |
| **Ditto FL (5-seed)** | **567.2 ± 14.8** |
| LightGBM (centralized) | 571.5 (572.0 ± 1.0 multiseed) |
| FedAvg (5-seed) | 808.8 ± 35.3 |
| FedProx | 827.7 |
| Centralized MLP | 872.4 |

**Ditto (560.5)** matches centralized LightGBM (571.5) and beats EIA day-ahead (765) — without sharing raw data. **FedAvg/FedProx lose** → personalization matters.

See [`results/phase3/fl_comparison_table.md`](../results/phase3/fl_comparison_table.md).

---

## Week 8 — Deep baseline gate (appendix only)

**Gate:** Did N-HiTS or Chronos beat LightGBM by >3% MAE **and** DM significance? **No.**

| Model | MAE (MWh) | Headline? |
|-------|----------:|:---------:|
| LightGBM | 571.5 | ✅ champion |
| N-HiTS | 2,228.4 ± 25.7 | appendix |
| Chronos | 20,215.9 | appendix |

DM+HLN **not required** — improvement clause fails by 4×+. Details: [WEEK8_DECISION.md](WEEK8_DECISION.md) · [WEEK8_APPENDIX_DEEP_BASELINES.md](WEEK8_APPENDIX_DEEP_BASELINES.md)

---

## Phase 6 — Explainability & economic value

| Item | Result |
|------|--------|
| SHAP top driver | `demand_forecast` (71% of \|SHAP\|) — then `demand_lag_24`, weather |
| MAE win vs EIA | **25.3%** (571 vs 765 MWh) |
| Portfolio value @ $45/MWh | **~$1.5B/yr** (20 BAs, annualized) |

See [`results/phase6/economic_value.md`](../results/phase6/economic_value.md) and [`results/phase6/shap_feature_ranking.csv`](../results/phase6/shap_feature_ranking.csv).

---

## Phase 7 — Paper & commercialization

| Deliverable | Path |
|-------------|------|
| Paper draft | [`docs/PAPER_DRAFT.md`](PAPER_DRAFT.md) |
| LaTeX source | [`paper/safegrid.tex`](../paper/safegrid.tex) |
| Auto tables + figures | [`results/phase7/`](../results/phase7/) |
| Commercial one-pager | [`outputs/commercial_demo/ONE_PAGER.md`](../outputs/commercial_demo/ONE_PAGER.md) |
| Demo script | [`docs/COMMERCIALIZATION_DEMO.md`](COMMERCIALIZATION_DEMO.md) |

Regenerate:

```powershell
.\make.ps1 phase7-complete
python scripts/export_results_for_review.py
```

---

## Reproduce

```powershell
pip install -e ".[fl,ml,privacy]"
.\make.ps1 build-data -DataConfig eia930_featured
.\make.ps1 phase2-eval
python scripts/run_week8.py --decision-only --skip-nhits --skip-chronos
.\make.ps1 phase3-complete
.\make.ps1 dp-sweep
python scripts/export_results_for_review.py
```

---

## Related docs

- [`docs/FORECAST_TASK.md`](FORECAST_TASK.md) — locked task definition
- [`docs/PHASE2_CHECKLIST.md`](PHASE2_CHECKLIST.md)
- [`docs/PHASE3_CHECKLIST.md`](PHASE3_CHECKLIST.md)
- [`docs/WEEK8_DECISION.md`](WEEK8_DECISION.md)
- [`docs/PHASE6_CHECKLIST.md`](PHASE6_CHECKLIST.md)
- [`docs/PHASE7_CHECKLIST.md`](PHASE7_CHECKLIST.md)
- [`docs/PAPER_DRAFT.md`](PAPER_DRAFT.md)
