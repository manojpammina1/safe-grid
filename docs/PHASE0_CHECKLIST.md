# Phase 0 Completion Checklist

**Target:** Infrastructure gate before Phase 1 (EIA-930 ETL)  
**Last updated:** 2026-06-03

Complete each step in order. Do not start Phase 1 until every box is checked.

---

## Step 1 — Install & package

- [ ] Python 3.11 venv created (`.\setup.ps1` or `pip install -e ".[dev,tracking]"`)
- [ ] `safegrid` importable: `python -c "import safegrid; print(safegrid.__version__)"`

## Step 2 — Secrets template (no keys in repo)

- [ ] Copy `.env.example` → `.env` locally
- [ ] Fill `EIA_API_KEY`, `NOAA_API_TOKEN`, `WANDB_*` in `.env` only (never commit)
- [ ] Confirm `.env` is gitignored: `git check-ignore -v .env`

## Step 3 — Unit tests

- [ ] `.\make.ps1 test` or `make test` passes
- [ ] Covers: metrics, DM+HLN, BH, bootstrap, conformal, CV, multi-seed mean±std

## Step 4 — Single-seed reproduce

- [ ] `.\make.ps1 reproduce -Seed 0` completes
- [ ] Outputs: `data/processed/sample_1mo.parquet`, `outputs/phase0_sample_1mo_reproduce/metrics_seed0.json`

## Step 5 — Multi-seed smoke (5 seeds)

- [ ] `.\make.ps1 multiseed` completes
- [ ] Output: `outputs/phase0_sample_1mo_multiseed/metrics_multiseed.json` with mean±std per metric

## Step 6 — W&B wiring

- [ ] Offline smoke: `WANDB_MODE=disabled` works in CI
- [ ] Optional online smoke: set `WANDB_MODE=online` in `.env`, run one experiment with `tracking.enabled=true`

## Step 7 — CI

- [ ] Push to GitHub; `.github/workflows/ci.yml` green (lint + test + reproduce)

## Step 8 — Compute budget (user sign-off)

- [ ] Complete [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md) and check the confirmation box
- [ ] Target: 300–500 GPU-hours (RTX 4090 local and/or rented A10G)

---

## Phase 0 = DONE when

All eight steps above are checked. Then proceed to **Phase 1, Week 3: EIA-930 ETL**.
