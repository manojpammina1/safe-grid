# SAFE-GRID benchmark export templates

These files support preparation of benchmark exports; this source repository does
not host a dataset deposit. `CITATION.cff` identifies the software only. A new dataset
export needs its own verified citation, version and distribution metadata.
Check `RELEASE_STATUS.json` and `protocol.yaml`: a validation prototype contains
2022–2024 only; a completed candidate also contains the authorized 2025/2026 runs.

Install the standalone scorer with `python -m pip install ./scorer`. Run from
this directory (or add `--root PATH`):

```text
safegrid-bench score baselines/local_lgbm_h1.parquet --split h1_2025
python -m safegrid_bench.reproduce --root . --out ../reproduction.json
```

The H1 alias exists only in a completed candidate. In a validation prototype use
`baselines/val/common/dfout_wfcst/local_lgbm.parquet --split val` instead.
The scorer needs no training package, GPU, credentials or network while scoring.
See `scorer/README.md` for schema, cold-start, cohort and quality-screen options.

`data/` contains raw task variables, not engineered lags. `indexes/` gives exact
scoring coverage. `origins/origins.parquet` lists the actual UTC targets for each
local-day origin, including 23/25-hour DST days. `stats/` contains training-only
or legally available target-history normalization. `baselines/registry.json`
identifies predictions and their expected metrics; `analysis/` preserves the
research analysis tables. Check file integrity using `CHECKSUMS.sha256`.

Primary track B is DF-out/forecast weather (`dfout_wfcst`); track A has no
weather (`dfout_wnone`). Track O uses realized weather as an oracle upper bound.
DF-in and row-shift cells are diagnostic reproductions with inputs inappropriate
for the primary cutoff. EIA forecasts are a later-information comparator.

Use validation for selection and H2 for future testing. These public historical
data cannot enforce an unseen test set for future users. The supplied workflow
seal and approved local plan document this study's order of operations; they
are not an external public preregistration or independent access audit.

Do not attribute the legacy manuscript's CNN/attention/GRU, PSO, pruning or SHAP
results to this MLP/LightGBM benchmark. No formal privacy guarantee or measured
network/economic benefit is established. Read `DATASHEET.md` and `LICENSES.md`.
