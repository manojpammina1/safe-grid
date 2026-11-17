# Safe-Grid manuscript sources

The publication title is **Safe-Grid: Input Timing and Cold-Start Transfer in
Day-Ahead Load Forecasting**. The series prefix has no number. The canonical
title is in `manuscript_metadata.json`; `manuscript_citation.bib` cites the
unpublished review manuscript. The active [manuscript and PDF](../reports/review_20261116/README.md)
use this title. Internal Paper A/B identifiers remain experiment identifiers.

The current hourly study is **Paper B**, separate from the original three-dataset
CNN/attention/GRU manuscript and the daily re-evaluation (Paper A).

`paper_b_template.md` describes the approved MLP/LightGBM study. After both
overall holdout completion receipts exist, generate the evidence report,
manuscript and scientific figures from the repository root:

```text
python -m scripts.build_completed_study_report --output reports/completed_b_NEW
```

Use a new output directory; existing reports are preserved. The builder refuses
incomplete or unauthorized holdouts. It reads frozen tables rather than fitting
or selecting models. Inspect every generated figure before delivery.

The literature's verified metadata and full-text screening evidence live in
`lit_review/`; `references.bib` retains the verified bibliography. Final author
metadata, venue formatting, source-licence approval, benchmark DOI reservation
and public-release consent remain author decisions.

The supplied original Word article has unresolved experimental provenance and
explanation-model issues. See `reports/manuscript_review/` for the response audit
and actionable author queries. Paper B results do not authenticate its Table 4/5
values, PSO experiment, pruning benefit or Random Forest SHAP figure.

## Historical draft

`safegrid.tex` is the older Phase 7 draft and does not describe the corrected,
approved Paper B evaluation. Its old headline/economic/privacy claims are not
current study findings. It is retained for provenance. Do not run
`scripts/build_paper.py` for this revision: it removes and recreates the existing
`results/phase7` directory, which this task expressly protects.
