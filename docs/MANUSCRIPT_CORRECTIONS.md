# Manuscript corrections (v5)

`legacy/manuscript/manuscript_v5_final.docx` must **not** claim results that have no artifact in this repo.

## Required edits before submission

1. **Remove all "CNN-GRU-Attention" / CGA claims** — model was never implemented or run (`safegrid/models/cga.py` is a stub).
2. **Replace with actual architecture:** `FedResidualMLP` — `demand = demand_forecast + MLP(features)` with per-BA normalization (Step 1 fix).
3. **Centralized champion:** LightGBM pooled MAE ~270 MWh (2024 test), not any deep model.
4. **FL numbers:** cite `outputs/eia930_fl_mlp_fedavg/` after re-run post-normalization.
5. **DP frontier:** cite `outputs/eia930_dp_fedavg_sweep/dp_epsilon_frontier.json`; note high-dimensional client-level DP utility collapse unless retuned (Step 3).
6. **Compression:** cite `outputs/eia930_fl_compression_sweep/`; note top-k savings are primarily comms, not accuracy gains.

## Do not publish without

- Updated tables from `fl-compare`, `compression_comparison`, and Week-8 decision in [WEEK8_DECISION.md](WEEK8_DECISION.md).
