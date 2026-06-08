# Phase 6 — Explainability & economic value

**Sign-off date:** 2026-06-08 — **COMPLETE**

## 6.1 SHAP feature analysis (LightGBM)

- [x] TreeExplainer on median-quantile LightGBM (fair `forecast_task.yaml` features)
- [x] Feature ranking CSV + bar plot
- [x] No banned features in top drivers (`demand_lag_1` absent)

**Top drivers:** `demand_forecast` (71%), `demand_lag_24` (19%), `demand_lag_168`, weather

**Artifacts:** `outputs/eia930_phase6/shap_feature_ranking.csv`, `shap_bar_lightgbm.png`

## 6.2 Economic value (MAE → USD)

- [x] LightGBM vs EIA day-ahead on 2024 test holdout
- [x] **25.3% MAE improvement** (571.5 vs 764.9 MWh)
- [x] Portfolio annualized value @ $45/MWh: **~$1.51B/yr** (20 BAs; sensitivity $35–55/MWh)
- [x] Per-BA breakdown in `economic_value.json`

**Artifacts:** `outputs/eia930_phase6/economic_value.json`, `economic_value.md`

## Commands

```powershell
pip install -e ".[ml,explain]"
.\make.ps1 phase2-eval    # if test_predictions.parquet missing
.\make.ps1 phase6-complete
python scripts/export_results_for_review.py
```

## Privacy framing (Option A — locked)

Formal **client-level DP** has no usable ε (Phase 4). Practical privacy = **Ditto FL** matching centralized accuracy without raw data sharing.

**Status: COMPLETE**
