# SAFE-GRID — Results for professor review

**Branch:** `1.0.0` · **Dataset:** EIA-930 (20 BAs) · **Test:** 2024 holdout · **Seed:** 0 unless noted

Full artifacts live in [`results/`](../results/REVIEW_SUMMARY.md) (committed to git). Raw Hydra runs stay in local `outputs/`.

---

## Executive summary

| Phase | Status | Headline result |
|-------|--------|-----------------|
| 2 — Baselines | Complete | **LightGBM MAE = 270 MWh**; Week 8 deep models do not beat it |
| 3 — Federated FL | Complete | **Ditto ≈ local MLP (~524 vs 527 MWh)**; FedAvg **911 MWh** |
| 4 — DP-FedAvg | Complete | Client-level DP **not usable** at target ε (see frontier) |
| 5 — Compression | Complete | **Top-k 10%** → ~90% comm savings, **774 MWh** (best FL in sweep) |

**Critical fix:** Per-BA feature/residual normalization (`safegrid/federated/scaling.py`) — without it FL MLP training was dominated by large BAs and metrics were misleading.

---

## Phase 2 — Week 8 deep baselines

Criterion: beat LightGBM only if pooled MAE improves **>3%** and DM+HLN **p_adj < 0.05** (Benjamini–Hochberg). DM+HLN skipped for sign-off (MAE gap is decisive).

| Model | Pooled test MAE (MWh) | Verdict |
|-------|----------------------:|---------|
| **LightGBM** | **269.7** | champion |
| N-HiTS (5-seed mean) | 2,853 | does not beat |
| Chronos zero-shot (`chronos-t5-small`) | 5,561 | does not beat |

See [`docs/WEEK8_DECISION.md`](WEEK8_DECISION.md) and [`results/phase2/week8_decision.json`](../results/phase2/week8_decision.json).

```powershell
.\make.ps1 week8-complete   # N-HiTS multiseed + Chronos + decision doc
```

---

## Phase 3 — Federated learning (post-normalization, tuned)

| Method | Pooled MAE (MWh) | Notes |
|--------|-----------------:|-------|
| LightGBM | **269.7** | Centralized champion |
| Ditto FL | **524.0** | Matches local (~527) |
| Local MLP | 527.1 | Per-BA, no federation |
| Centralized MLP | 824.5 | Pooled training |
| FedAvg | 910.6 | 40% of clients beat local |
| FedProx | 994.6 | |

Hyperparameters: `configs/experiments/eia930_fl_mlp_tuned.yaml` (`lr=0.01`, `local_epochs=3`, `num_rounds=10`).

See [`results/phase3/fl_comparison_table.md`](../results/phase3/fl_comparison_table.md).

---

## Phase 4 — Differential privacy

DP-FedAvg with Opacus-style client updates. At 20 clients and ~30k parameters, privacy budget exhausts quickly:

| Setting | Pooled MAE (MWh) |
|---------|-----------------:|
| No DP | 911 |
| ε = 8 | ~5,696 |
| ε = 4 | ~97,638 |

See [`results/phase4/dp_epsilon_frontier.json`](../results/phase4/dp_epsilon_frontier.json).

**Interpretation:** Useful for documenting the privacy–utility tradeoff; not a deployable ε for this architecture without architectural changes (smaller model, fewer rounds, or centralized DP).

---

## Phase 5 — Communication compression

| Method | MAE (MWh) | Comm savings |
|--------|----------:|-------------:|
| Dense FedAvg | 911 | 0% |
| Top-k 10% | **774** | ~90% |
| Magnitude prune 50% | (see JSON) | — |
| 8-bit quantize | (see JSON) | — |

See [`results/phase5/compression_frontier.json`](../results/phase5/compression_frontier.json).

---

## Reproduce locally

```powershell
pip install -e ".[fl,ml,privacy]"
.\make.ps1 build-data          # requires EIA-930 processed parquet
.\make.ps1 phase3-complete
.\make.ps1 dp-sweep
.\make.ps1 compression-sweep
python scripts/export_results_for_review.py
```

---

## Related docs

- [`docs/PHASE2_CHECKLIST.md`](PHASE2_CHECKLIST.md) — Phase 2 sign-off (incl. Week 8)
- [`docs/WEEK8_DECISION.md`](WEEK8_DECISION.md) — deep baseline decision record
- [`docs/PHASE3_CHECKLIST.md`](PHASE3_CHECKLIST.md) — Phase 3 sign-off
- [`docs/PHASE4_CHECKLIST.md`](PHASE4_CHECKLIST.md) — Phase 4 sign-off
- [`docs/PHASE5_CHECKLIST.md`](PHASE5_CHECKLIST.md) — Phase 5 sign-off
- [`docs/MANUSCRIPT_CORRECTIONS.md`](MANUSCRIPT_CORRECTIONS.md) — Paper text updates
