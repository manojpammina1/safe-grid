# Manuscript v5 addendum (apply to `legacy/manuscript/manuscript_v5_final.docx`)

Automated edit was not applied in-repo (binary doc). Apply these replacements manually or run:

```powershell
pip install python-docx
python scripts/patch_manuscript_v5.py
```

## Required replacements

| Remove / replace | With |
|------------------|------|
| CNN-GRU-Attention / CGA | **FedResidualMLP** (residual MLP on forecast-safe features) |
| Any CGA accuracy numbers | Remove — no artifact exists |
| LightGBM ~270 MWh | **571.5 MWh** (fair day-ahead; 270 withdrawn — `demand_lag_1` leak) |
| Centralized deep SOTA claim | **LightGBM 571.5 MWh**; N-HiTS/Chronos appendix-only |
| FedAvg as FL success | **Ditto 567.2 ± 14.8 MWh** matches centralized; FedAvg **808.8 MWh** negative |
| DP as practical privacy | **No usable ε**; practical privacy = Ditto FL without raw data export |

## Tables to cite from repo (2026-06-08 fair runs)

- Phase 2 champion: LightGBM **571.5 MWh** — `results/phase2/lightgbm_metrics_seed0.json`
- EIA baseline: **764.9 MWh** — `results/phase2/baseline_comparison.json`
- FL comparison: `results/phase3/fl_comparison_table.md`
- DP frontier: `results/phase4/dp_epsilon_frontier.json`
- Compression: `results/phase5/compression_comparison.md`
- Phase 6: `results/phase6/economic_value.md`, `shap_feature_ranking.csv`
- Paper figures: `outputs/paper/figures/` (regenerate via `scripts/build_paper.py`)

See also [MANUSCRIPT_CORRECTIONS.md](MANUSCRIPT_CORRECTIONS.md) and [PAPER_DRAFT.md](PAPER_DRAFT.md).
