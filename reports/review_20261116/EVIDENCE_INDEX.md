# Research evidence and artifact index

## Portable evidence in Git

| Component | Location |
|---|---|
| Frozen plan and authorization | [prereg_b.yaml](../../configs/prereg_b.yaml), [freeze_b.json](../../configs/freeze_b.json) |
| Validation, HRRR checks, station coverage, selection and budgets | [Validation evidence](../validation_b/README.md) |
| H1/H2 tables, access and completion receipts | [Holdout evidence](../holdout_b/README.md), [H1](../holdout_b/H1/), [H2](../holdout_b/H2/) |
| Standalone fresh-environment reproduction | [Acceptance record](../benchmark_full/README.md), [metrics](../benchmark_full/acceptance.json), [environment](../benchmark_full/environment.json), [determinism](../benchmark_full/determinism.json) |
| Current complete results with portable links | [RESULTS.md](RESULTS.md) |
| Six scientific figures in PNG and PDF | [Figures](../completed_b_20261111_v3/figures/) |
| Current article, editorial mapping and venue assessment | [Review index](README.md) |
| Source verification, extraction, search and screening | [Literature index](../../lit_review/README.md) |
| Tests and protected-file integrity | [171-test log](pytest.txt), [validation receipt](validation.json) |

## Large artifacts

The versioned GitHub release URLs, file sizes and server-verified SHA-256 values
are recorded in [github_upload.json](github_upload.json) after upload.

The immutable experimental archive is **SAFE-GRID-DA20-private-candidate-v1.zip**:
887,819,059 bytes; SHA-256
`a2cafa63843913b6db0421d6e0d9ee588093edcbad1fe98b02161c16454c8964`.
It contains the released task data, warmup, exact origins/indexes, normalization,
225 baseline prediction entries, analysis tables, provenance and scorer 0.1.2.
It has 634 files including its checksum manifest and passed CRC verification.
Original candidate bytes and original acceptance receipts remain unchanged.

The review-evidence ZIP contains current authorship, article and literature
updates and portable tables. Its own checksum manifest and upload receipt
distinguish it from the frozen v1 experimental archive. The research code is
also preserved in Git, with commits describing each completed task.

## Independent scoring

Extract the experimental archive into a new folder. With Python 3.11.9, follow
its scorer README and the pinned versions in protocol.yaml. The verified setup
copies the scorer to a build staging directory before pip installation, keeping
the extracted checksum manifest immutable. Then, from the candidate directory:

```text
safegrid-bench score baselines/local_lgbm_h1.parquet --split h1_2025
python -m safegrid_bench.reproduce --root . --out ../review-reproduction.json --workers 4
```

The reference H1 local-LightGBM median nMAE is 0.044152848567834864, and its
self-harm share is zero. Full reproduction uses only release files and the
scorer; no model fitting, research package, Torch, LightGBM or Flower is needed.
Worker count can be adapted to reviewer hardware; the recorded original
acceptance used 24 CPU workers with one numerical/Arrow thread per worker.

## Interpretation and access boundaries

The plan was locally approved and frozen before holdout access, not publicly
timestamped as an external preregistration. H2 is the later-year robustness
repeat. EIA forecast information may be later than the primary model's cutoff;
observed weather is an explicitly labeled oracle. Historical raw-load vintages
are not reconstructed. Independent reproduction verifies the recorded metrics,
not an operational deployment or a claim of data-source perfection.

Third-party literature PDFs and raw search/API responses are not uploaded.
Primary URLs, metadata and hashes document source verification. The inaccessible
Tang seed and unread contextual records cannot support absence claims.

No public benchmark DOI has been reserved. The input archive DOI
10.5281/zenodo.23856424 must not be cited as the new benchmark DOI.
