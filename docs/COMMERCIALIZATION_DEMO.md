# SAFE-GRID — Commercialization demo guide

**Positioning:** Shadow-mode forecasting demo for balancing authorities — beat published day-ahead error without centralizing raw load data. Not a shipped product until pilot infrastructure exists.

---

## Elevator pitch (30 s)

SAFE-GRID cuts day-ahead load forecast error by **25%** versus EIA published forecasts on a 2024 holdout across **20 balancing authorities**. A **federated Ditto** deployment matches centralized accuracy (**567 vs 572 MWh MAE**) while keeping data on-premise. At a **$45/MWh** proxy, the **proxy portfolio value** is roughly **$1.5 billion per year** in error reduction — **not guaranteed savings** — explainable, reproducible, and honest about what does *not* work (naive FedAvg, formal DP, un-tuned deep models). Weather inputs in the research demo use **realized LCD temperatures** (weather/proxy features); commercial pilots should use **forecast weather**.

---

## Proof points (show these)

| Claim | Number | Artifact |
|-------|-------:|----------|
| Beat operator forecast | 571.5 vs 764.9 MWh | `results/phase2/lightgbm_metrics_seed0.json` |
| Federated parity | 567.2 ± 14.8 MWh (Ditto) | `results/phase3/fl_metrics_ditto_multiseed.json` |
| Proxy portfolio value | ~$1.51B/yr @ $45/MWh (not guaranteed) | `results/phase6/economic_value.md` |
| Explainability | 71% SHAP on `demand_forecast` | `results/phase6/shap_feature_ranking.csv` |
| Fair protocol | no same-day peek | `configs/forecast_task.yaml` |

---

## Demo script (15 minutes)

### Slide 1 — Problem
ISOs and utilities lose money on day-ahead commitment when load forecasts miss. Collaborating across BAs is hard because load data is sensitive.

### Slide 2 — Fair evaluation
Show `forecast_task.yaml`: predict all of tomorrow from end-of-today information. **No `demand_lag_1`.** This is why an earlier 270 MWh result was withdrawn.

### Slide 3 — Headline accuracy
Bar chart: `outputs/paper/figures/fig_mae_comparison.png`  
Narrative: LightGBM beats EIA; Local MLP slightly better; Ditto ≈ LightGBM; FedAvg worse than local.

### Slide 4 — Federated value
"Ditto lets each BA keep raw data local but still learn a shared representation + personal head." Contrast FedAvg at ~809 MWh.

### Slide 5 — Explainability
SHAP bar: operator forecast + 24h/168h lags + weather. Builds trust with dispatchers.

### Slide 6 — Economics
`fig_economic_value.png` or table from `economic_value.md`. Stress this is a **proxy** (flat $/MWh), not nodal LMP.

### Slide 7 — Honest limits (builds credibility)
- Formal DP: no usable ε (show `fig_dp_frontier.png` briefly — 30 s max)
- Deep models: appendix only (N-HiTS ~2228 MWh)
- Not a production SCADA integration yet — shadow mode / research prototype

### Slide 8 — Ask
Paid pilot: 90-day shadow forecast; customer daily CSV; weekly PDF + dashboard; ≥10% MAE win; optional on-prem Ditto node. See `docs/PAID_PILOT_SOW.md`.

---

## What NOT to lead with

- N-HiTS / Chronos as "AI champions"
- 270 MWh LightGBM (invalid — feature leak)
- DP as a privacy product (negative utility)
- Horizon h+1 metrics as headline (diagnostic only; see `FORECAST_TASK.md`)

---

## Regenerate demo pack

```powershell
pip install -e ".[demo]"
python scripts/export_demo_data.py
.\make.ps1 demo
```

**Interactive app:** `demo/app.py` — see [`docs/INTERACTIVE_DEMO_PLAN.md`](INTERACTIVE_DEMO_PLAN.md)

Output: `outputs/commercial_demo/ONE_PAGER.md`, `metrics_summary.json`, `figures/`

---

## Sample customer FAQ

**Q: Do you need our raw AMI data?**  
A: For Ditto FL, raw series stay local; only model updates are shared. Centralized LightGBM requires pooled features for training — offer federated path first.

**Q: How is this different from our internal model?**  
A: Benchmark against your published day-ahead series the same way we benchmark EIA — shadow mode, same MAE definition.

**Q: GDPR / CCPA?**  
A: Federated path minimizes transfer; formal DP tested and not recommended at client-level ε. Document secure aggregation + access controls instead.
