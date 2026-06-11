# Results bundle (tracked for review)

This folder holds **curated experiment outputs** copied from `outputs/` (which stays gitignored).

| Path | Description |
|------|-------------|
| `REVIEW_SUMMARY.md` | One-page headline metrics for professor review |
| `phase2/` | LightGBM baseline, N-HiTS, Chronos, Week 8 decision |
| `phase3/` | FL comparison table, FedAvg metrics, hyperparameter grid |
| `phase4/` | DP-FedAvg ε frontier |
| `phase5/` | Communication compression frontier and comparison |
| `phase6/` | SHAP feature ranking + economic value (MAE→USD) |
| `phase7/` | Paper tables, figures, draft (after `build_paper.py`) |

Regenerate after new runs:

```powershell
python scripts/export_results_for_review.py
```
