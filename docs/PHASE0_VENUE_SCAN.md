# Phase 0.1 — Venue & Toolchain Scan (Week 1, Day 1)

**Date:** 2026-06-03  
**Status:** Initial scan — re-validate before Phase 1 gate

## Target venue: IEEE Transactions on Smart Grid (TSG)

| Item | Finding | Action |
|------|---------|--------|
| Scope fit | TSG publishes grid analytics, forecasting, privacy, and FL-adjacent work | Confirmed fit for trade-off frontier framing |
| Submission | IEEE Author Portal; typical article 10–14 pages double-column | Plan figures-first; 7 headline figures locked |
| Open access | Hybrid OA available (APC applies) | Decide at acceptance; repo stays Apache 2.0 regardless |
| Data policy | Reproducibility increasingly expected | Public repo + frozen commit at submission (locked) |
| Recent issues | Scan 2024–2025 TSG for federated / DP / load forecasting papers | Run literature pass Week 17; cite in Related Work |

## Toolchain validation

| Tool | Version check | Notes |
|------|---------------|-------|
| PyTorch | ≥2.2 | Required for opacus, neuralforecast |
| Flower (flwr) | ≥1.8 | FL simulator — Phase 3 |
| opacus | ≥1.4 | Record-level DP-SGD — Phase 4 |
| neuralforecast | ≥1.7 | N-HiTS baseline — Phase 2 |
| pytorch-forecasting | ≥1.0 | TFT baseline — Phase 2 |
| Chronos (HF) | transformers ≥4.40 | Zero-shot baseline — Phase 2 |
| Optuna | ≥3.6 | TPE HPO — replaces PSO from v1 |
| Hydra | ≥1.3 | Config management — **implemented Phase 0** |
| W&B | ≥0.16 | Tracking — wired with offline/disabled fallback |

## Scope freeze (locked)

- **Contribution:** Accuracy / privacy / communication / fairness trade-offs on U.S. EIA-930 BAs — not architecture novelty unless Week-8 criterion met
- **Horizons:** h+1 and h+24 direct multi-output only
- **FL primary:** 20 cross-region BA clients
- **DP:** client-level DP-FedAvg primary; record-level opacus secondary
- **Eval:** rolling-origin 6×30-day CV, 12-month holdout, 5 seeds, DM+HLN+BH, conformal 90% intervals
- **v1 codebase:** retained at repo root (notebook + aligned CSVs) for reference; new work in `safegrid/` package

## Phase 0 acceptance checklist

- [x] `make test` passes in CI
- [x] `make reproduce SEED=0` runs end-to-end on 1-month sample
- [x] Metrics, stats, conformal, CV, multi-seed mean±std unit-tested
- [x] W&B logging wired (offline/disabled OK for CI)
- [ ] Compute capacity confirmed — see [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md)

**Full gate:** [PHASE0_CHECKLIST.md](PHASE0_CHECKLIST.md) (8 steps; Step 8 = compute sign-off)
