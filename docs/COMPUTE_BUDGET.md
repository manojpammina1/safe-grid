# Compute Budget — Phase 0 Sign-off

**Research target:** 300–500 GPU-hours over 20 weeks  
**Reference hardware:** RTX 4090 (local) and/or rented A10G

---

## Budget breakdown (locked plan)

| Phase | Workload | Est. GPU-hours |
|-------|----------|----------------|
| 2 | Baselines + HPO (11 models × 5 seeds × 12h wall-clock each, parallelized) | 150–250 |
| 3 | FL methods (6 × 2 participation × 5 seeds) | 80–120 |
| 4 | DP ε sweep + MIA | 40–60 |
| 5 | Communication pruning sweep | 20–30 |
| 2–6 | Retries, ablations, diagnostics | 30–50 |
| **Total** | | **320–510** |

CPU-only paths (EIA ETL, metrics, conformal) run locally without GPU budget.

---

## Your setup (fill in)

| Item | Value |
|------|-------|
| Local GPU | e.g. RTX 4090 / none |
| Cloud provider | e.g. Lambda, RunPod, Vast.ai |
| Pre-purchased hours | |
| $ budget cap | |
| Expected start date | |

---

## Rolling cost dashboard (update weekly from Week 2)

| Week | GPU-hours used | Cumulative | Notes |
|------|----------------|------------|-------|
| 0 | | | Phase 0 infra only |
| 1 | | | |
| 2 | | | **Pre-purchase cloud hours here** |

---

## Confirmation (required for Phase 0 gate)

- [ ] I confirm compute capacity is available or pre-purchased for ≥300 GPU-hours before Phase 2 baseline training begins.

**Signed off by:** ___Sai Kalyani____________  
**Date:** ___6/4/2026____________
> Phase 0 code work can finish before this box is checked, but **Phase 1 ETL should not start until Steps 1–7 in [PHASE0_CHECKLIST.md](PHASE0_CHECKLIST.md) are done**, and Phase 2 should not start until compute is confirmed here.
