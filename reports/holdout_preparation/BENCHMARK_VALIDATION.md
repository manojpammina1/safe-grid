# Standalone benchmark verification on validation

This is a development-only acceptance check on 2022–2024, not completion of the
2025/2026 scoring or public release. No holdout was exported in these prototypes.

- Final tested scorer: **0.1.1**, source commit `08b5222`.
- Two complete exports, `outputs/benchmark_validation_prototype_v4` and `v5`,
  have identical SHA-256 manifests for **228 files**. Manifest SHA-256:
  `952788f08a2b11b13f67427664f0bade1d5960d1c97fd4065d0535051d627551`.
- A separate virtual environment contains only the local scorer and scientific
  dependencies. `safegrid`, Torch and LightGBM are absent, PYTHONPATH is empty,
  user site packages are disabled, and every installed scorer module matches the
  copied release bytes.
- All **75** baseline entries reproduce: 56 main leakage entries, seven expanded
  primary entries and 12 cold-start entries including the secondary pooled hybrid.
  All per-BA and cold seed/fold metrics pass `rtol=atol=1e-12`.
- Eight research tables reproduce from those rescored predictions: leakage
  per-BA/seed and per-BA metrics, ladder, effects, claim inflation, cold-start
  ratios/decomposition and the hybrid-control summary. Bootstrap settings and
  ratio ordering are preserved. Training budgets and source metadata are
  checksum-verified records, not independently remeasured training/network costs.
- The CLI scores the valid local baseline and reports zero self-harm. A file
  without `yhat` fails validation with exit code 2 and a clear missing-column
  error. Coverage/origin/duplicate/nonfinite failures also have unit coverage.
- The candidate is **322,302,283 bytes** uncompressed; its local deterministic
  ZIP is **312,810,460 bytes**, containing 229 files including the checksum
  manifest. Proposed upload count is one ZIP. This fits the verified
  [Zenodo default 50 GB / 100-file limits](https://help.zenodo.org/docs/deposit/manage-files/).
  No upload occurred; the complete holdout release needs its own size check.
- The full isolated suite passes **170 tests**, with two pre-existing NumPy
  horizon warnings. All **34** pre-existing `results/` files still match the
  initial backup by SHA-256; there are no additions or removals there.

## Evidence

The JSON receipts and pytest log in this directory retain the complete check
results: `benchmark_validation_reproduction_v4.json`,
`benchmark_fresh_environment_v4.json`, `benchmark_determinism_validation_v4.json`,
`benchmark_size_validation_v4.json`, `pytest_standalone_and_scheduler.txt`, and
`results_integrity_after_benchmark.json`. Command/install logs and the exact
exports remain under `outputs/`.

Earlier v2/v3 receipts and environment records are retained as development
history. A CLI check on 0.1.0 exposed CSV round-trip noise causing a baseline to
be counted as harming itself. Scorer 0.1.1 labels ratios within 1e-12 of a harm
threshold as numerical ties. All **202 data, prediction, normalization, reference
and analysis files** are byte-identical between v2 and v4. No frozen hypothesis,
model weight, prediction or experimental choice changed.

Datasheet, licence notices and citation metadata are drafts for author review.
Authors, final benchmark name, DOI reservation, source-licence approval and
repository-owner public-release consent remain pending. The input archive DOI
10.5281/zenodo.23856424 is not a SAFE-GRID benchmark DOI.
