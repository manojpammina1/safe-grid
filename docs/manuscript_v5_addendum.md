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
| Centralized deep SOTA claim | **LightGBM ~270 MWh** pooled test MAE |

## Tables to cite from repo (2026-06-04 runs)

- Phase 2 champion: LightGBM 269.7 MWh — `outputs/eia930_lightgbm/metrics_seed0.json`
- FL comparison: `outputs/eia930_fl_comparison/fl_comparison_table.md`
- DP frontier: `outputs/eia930_dp_fedavg_sweep/dp_epsilon_frontier.json`
- Compression: `outputs/eia930_fl_compression_comparison/compression_comparison.md`

See also [MANUSCRIPT_CORRECTIONS.md](MANUSCRIPT_CORRECTIONS.md).
