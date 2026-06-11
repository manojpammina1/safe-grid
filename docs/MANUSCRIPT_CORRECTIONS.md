# Manuscript corrections (v5 → fair day-ahead)

`legacy/manuscript/manuscript_v5_final.docx` must **not** claim results that have no artifact in this repo.

## Required edits before submission

1. **Remove all "CNN-GRU-Attention" / CGA claims** — model was never implemented or run (`safegrid/models/cga.py` is a stub).
2. **Replace with actual architecture:** `FedResidualMLP` — `demand = demand_forecast + MLP(features)` with per-BA normalization.
3. **Centralized champion:** LightGBM pooled MAE **571.5 MWh** (fair day-ahead, 2024 test) — **not** 270 MWh (withdrawn: used banned `demand_lag_1`).
4. **Operator baseline:** EIA day-ahead **764.9 MWh**; ~25% MAE improvement (DM p≈0).
5. **FL numbers:** Local MLP **557.7 ± 11.5**, Ditto **567.2 ± 14.8**, FedAvg **808.8 ± 35.3** — cite `results/phase3/`.
6. **DP frontier:** cite `results/phase4/dp_epsilon_frontier.json`; **no usable ε** — honest negative result.
7. **Deep baselines:** N-HiTS **2228.4 ± 25.7**, Chronos **20215.9** — appendix only; Week 8 gate failed.
8. **Compression:** cite `results/phase5/`; comms savings primary, not accuracy gains.

## Do not publish without

- Updated tables from `python scripts/build_paper.py` and Week-8 decision in [WEEK8_DECISION.md](WEEK8_DECISION.md).
- Phase 6 SHAP + economic value (`results/phase6/`).
- Fair protocol citation: [FORECAST_TASK.md](FORECAST_TASK.md).

## Auto-generated paper bundle

```powershell
python scripts/build_paper.py
```

→ `outputs/paper/tables/`, `outputs/paper/figures/`, `docs/PAPER_DRAFT.md` copy.
