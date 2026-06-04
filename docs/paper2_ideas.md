# Paper 2 — deferred scope

Items explicitly **not** in the IEEE TSG v1 submission. Do not claim results for these in the manuscript.

## From original plan (moved out of v1)

- **CGA (CNN-GRU-Attention)** — `safegrid/models/cga.py` is a placeholder only; never trained or evaluated
- **ERCOT cross-silo FL** — 5-ISO regime with zonal clients
- Graph neural network over transmission topology
- Secure aggregation (SecAgg) production hardening
- Multi-horizon recursive forecasting beyond h+1 / h+24
- Real-time streaming FL with concept-drift detectors
- Transfer learning from Chronos / TimesFM to small BAs
- TFT full HPO (optional if Chronos + N-HiTS suffice for Week-8)

## v1 focus instead

Privacy–utility–communication–fairness **frontier study** on EIA-930 (20 BAs), with LightGBM as centralized champion and FedResidualMLP for FL/DP/compression experiments.
