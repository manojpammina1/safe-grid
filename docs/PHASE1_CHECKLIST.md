# Phase 1 — Data pipeline acceptance checklist
# Last updated: 2026-06-04

## 1.1 EIA-930

- [x] `build_data.py --config-name eia930_v1` produces parquet (bulk CSV path)
- [x] Top 20 BAs ranked from 2023 bulk demand (Grid Monitor codes)
- [x] Hourly 2022-01-01 → 2024-11-30 (Zenodo v11 archive end; Dec 2024 N/A in bulk)
- [x] Fields: demand, demand_forecast, net_generation, total_interchange
- [x] Validation report: `data/processed/eia930_v1_validation.json`
- [x] Dataset card: `docs/DATASET_CARD_eia930_v1.md`

**Latest build:** 511,152 rows, 20 BAs, 0 gap flags

## 1.2 NOAA weather

- [x] NOAA client + BA station map skeleton (`safegrid/data/noaa.py`)
- [x] Cache under `data/raw/noaa/`
- [ ] Full LCD station weighting (1–3 stations per BA) — Week 4 refinement
- [ ] Verify real NOAA temps (many stations returned empty; seasonal proxy used)

## 1.3 ERCOT zonal

- [ ] `safegrid/data/ercot.py` ETL — deferred (cross-silo appendix)

## 1.4 Feature pipeline

- [x] Temporal, lags, rolling, weather features on EIA data
- [x] `build_data.py --config-name eia930_featured`
- [x] Output: `data/processed/eia930_featured.parquet` (499,138 rows after lag dropna)

## 1.5 Splits (locked)

- [x] Train ≤ 2023-06-30, val ≤ 2023-12-31, test ≥ 2024-01-01
- [x] Metadata: `data/processed/eia930_featured_meta.json`
- [ ] Rolling-origin CV wired to EIA featured data (eval harness exists; experiment TBD)

## Phase 1 acceptance gate

- [x] CLI `safegrid data build` path works end-to-end (via `make.ps1 build-data`)
- [x] Validation report committed path documented
- [x] Dataset card committed
- [ ] Weather-station mapping table in dataset card (partial — hardcoded map in code)

**Sign-off:** Phase 1 core ETL + features **DONE**; NOAA/ERCOT polish remains before Phase 2 deep models.
