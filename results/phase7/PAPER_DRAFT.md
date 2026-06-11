# SAFE-GRID: Federated Day-Ahead Load Forecasting with Honest Privacy–Utility Tradeoffs

**Status:** Phase 7 draft (2026-06-08) · **Target:** professor review → venue submission  
**Artifacts:** `outputs/paper/`, `results/phase7/`, `results/REVIEW_SUMMARY.md`

---

## Abstract

We evaluate federated learning (FL) for day-ahead electricity load forecasting across 20 U.S. balancing authorities using EIA-930 hourly data. A locked **fair day-ahead protocol** (predict all 24 hours of D+1 from information available at end-of-day D; no same-day demand peek) yields a centralized **LightGBM** champion at **571.5 MWh** pooled MAE, beating the published **EIA day-ahead baseline (764.9 MWh)** by **25.3%**. **Ditto FL (567.2 ± 14.8 MWh)** matches centralized accuracy without sharing raw load series; **local MLP (557.7 ± 11.5 MWh)** is best overall. Naive **FedAvg (808.8 ± 35.3 MWh)** fails on heterogeneous BAs. Client-level differential privacy collapses utility at every tested ε. Deep baselines (N-HiTS, Chronos) are appendix-only and do not beat gradient boosting. SHAP analysis shows the operator forecast and 24h lags dominate; annualized portfolio value at $45/MWh is ~$1.51B/yr.

---

## 1. Introduction

Day-ahead load forecasts drive unit commitment, reserve procurement, and market participation. ISOs publish day-ahead demand forecasts; researchers often compare against naive baselines but rarely against the operator forecast under a **leak-free** protocol. Federated learning promises multi-utility collaboration without centralizing sensitive load data, yet personalization, privacy, and communication costs interact in ways that are easy to overclaim.

**Contributions.**

1. A reproducible **fair day-ahead task** (`configs/forecast_task.yaml`) applied uniformly to centralized, FL, DP, and deep models.
2. Evidence that **feature-rich LightGBM** beats EIA day-ahead by ~25% on 2024 holdout (DM p≈0).
3. **Ditto FL** matching centralized LightGBM; **FedAvg** as a negative baseline motivating personalization.
4. Honest **DP-FedAvg frontier**: no usable ε at client-level DP on high-dimensional updates.
5. **SHAP + economic valuation** linking MAE gains to ~$1.5B/yr portfolio proxy.

**Non-claims (appendix / negative results).** N-HiTS and Chronos do not beat LightGBM. Prior 270 MWh LightGBM result withdrawn (used banned `demand_lag_1`). Formal DP is not a practical deployment option under tested settings.

---

## 2. Data and task

- **Source:** EIA-930 hourly demand, 20 balancing authorities, featured parquet (`data/processed/eia930_featured.parquet`).
- **Splits:** train ≤ 2023-06-30, val ≤ 2023-12-31, test = 2024 (chronological).
- **Target:** hourly demand (MWh).
- **Protocol:** standing at end-of-day D, predict hours 0–23 of D+1; allowed lags ≥ 24h; **banned** `demand_lag_1`, rolling 24h stats, `temp_lag_1`.
- **Primary metric:** pooled test MAE (MWh) across all BA-hour rows in 2024 holdout.

See `docs/FORECAST_TASK.md` for horizon diagnostics (pooled MAE < h+1 < h+24 is expected under aligned `demand_forecast`).

---

## 3. Methods

### 3.1 Centralized baselines

- **LightGBM** (median quantile): exogenous + lag features + `demand_forecast`.
- **Naive:** same-hour yesterday, seasonal naive 168h.
- **EIA day-ahead:** published `demand_forecast` as prediction (operator baseline).

### 3.2 Federated FedResidualMLP

`demand_hat = demand_forecast + MLP(features)` with per-BA normalization. Algorithms: local-only, FedAvg, FedProx, Ditto (personalization). Multiseed (5 seeds) for local, Ditto, FedAvg.

### 3.3 Privacy and compression

- **DP-FedAvg:** client-level Gaussian mechanism; ε ∈ {0.5, 1, 2, 4, 8, ∞}.
- **Compression:** top-k, magnitude pruning, 8-bit quantization on FedAvg updates.

### 3.4 Explainability and economics

Tree SHAP on fair LightGBM; MAE improvement translated to MWh error reduction and USD via configurable $/MWh proxy.

---

## 4. Results

### 4.1 Main accuracy (Table 1)

| Method | Pooled MAE (MWh) |
|--------|-----------------:|
| Local MLP (5-seed) | 557.7 ± 11.5 |
| Ditto FL (5-seed) | 567.2 ± 14.8 |
| LightGBM | 571.5 |
| EIA day-ahead | 764.9 |
| FedAvg FL (5-seed) | 808.8 ± 35.3 |

**Takeaway:** Centralized GBM beats the operator forecast; Ditto FL achieves similar accuracy without raw data pooling; FedAvg hurts on heterogeneous BAs.

### 4.2 Week 8 deep baseline gate

N-HiTS (2228.4 ± 25.7 MWh) and Chronos (20,215.9 MWh) fail the >3% improvement gate vs LightGBM; DM tests not required. **Headline champion: LightGBM.**

### 4.3 Privacy (Table 2 — appendix)

| ε | MAE (MWh) |
|---|----------:|
| 8 | 6,208 |
| ∞ (no DP) | 806 |

No practical ε; practical privacy story = federated Ditto without raw export.

### 4.4 Compression (Phase 5)

Top-k and quantization reduce communication 50–90% with modest MAE change vs uncompressed FedAvg (~911 MWh); primarily a comms story.

### 4.5 Explainability and value

Top SHAP: `demand_forecast` (71%), `demand_lag_24` (19%). **25.3% MAE win → ~$1.51B/yr** @ $45/MWh (20 BAs, annualized).

---

## 5. Discussion

**Why LightGBM wins.** Tabular lags + operator forecast + weather capture most signal under fair constraints; deep sequence models underperform without leak-prone features.

**FL deployment.** Ditto closes the gap to centralized GBM; utilities can collaborate on model updates while retaining local data. FedAvg is insufficient for BA heterogeneity.

**Privacy honesty.** Client-level DP on high-dimensional FL updates is not deployment-ready; paper should state negative result clearly (Option A framing in Phase 4 checklist).

**Limitations.** Single price proxy for economics; 2024 test only; no real-time operator integration; Chronos/N-HiTS not tuned per-BA.

---

## 6. Conclusion

Under a fair day-ahead protocol, SAFE-GRID shows that (1) gradient boosting beats EIA day-ahead materially, (2) Ditto FL matches centralized accuracy without raw data sharing, and (3) naive FL and formal DP fail complementary goals. Deep models belong in the appendix. Next work: per-BA calibration, live shadow deployment, and alternative privacy (aggregation-level or secure aggregation only).

---

## Figures and tables (auto-generated)

Run `python scripts/build_paper.py` → `outputs/paper/figures/`, `outputs/paper/tables/`.

| Artifact | Description |
|----------|-------------|
| `fig_mae_comparison.png` | Headline MAE bar chart |
| `fig_shap_ranking.png` | SHAP feature shares |
| `fig_dp_frontier.png` | DP utility collapse |
| `fig_economic_value.png` | Price sensitivity |
| `table_main_results.md` | Table 1 source |

---

## References (placeholder)

- EIA-930 data documentation
- McMahan et al., FedAvg
- Li et al., Ditto
- Olson et al., LightGBM
- Lundberg & Lee, SHAP

---

## Submission checklist

- [ ] Replace legacy `manuscript_v5_final.docx` claims (see `docs/MANUSCRIPT_CORRECTIONS.md`)
- [ ] Insert auto-generated figures
- [ ] Move N-HiTS/Chronos to appendix
- [ ] DM+HLN table for LightGBM vs EIA (Phase 2 artifact)
- [ ] Author affiliations and data availability statement
