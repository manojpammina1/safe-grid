# Demo data bundle (committed artifact)

Lightweight JSON exported from curated `results/` — **safe to commit** and ship in Docker / Streamlit Cloud.

| File | Source |
|------|--------|
| `economic_value.json` | `results/phase6/economic_value.json` |
| `fl_comparison.json` | `results/phase3/fl_comparison_table.json` |
| `dp_frontier.json` | `results/phase4/dp_epsilon_frontier.json` |
| `shap_ranking.json` | `results/phase6/shap_feature_ranking.csv` |
| `timeseries_sample.json` | Jan 8–14 2024 holdout week from test predictions |
| `manifest.json` | Export metadata |

**Regenerate** (requires local experiment outputs):

```powershell
python scripts/export_demo_data.py
```

Do **not** commit `data/processed/` or customer pilot data — only this bundle.
