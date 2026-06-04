# Phase 1 — Data pipeline acceptance checklist
# Last updated: 2026-06-04 · **Phase 1 signed off** (move to Phase 2)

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
- [ ] Full LCD station weighting (1–3 stations per BA) — **deferred** (v1: one anchor station per BA)
- [x] Verify real NOAA temps — LCD v2 `HourlyDryBulbTemperature` (2026-06-04: 499,138 rows, 100% non-null per BA, range −9.9–118.9 °F)

## 1.3 ERCOT zonal

- [ ] `safegrid/data/ercot.py` ETL — **deferred** (cross-silo appendix; not required for Phase 1 gate)

## 1.4 Feature pipeline

- [x] Temporal, lags, rolling, weather features on EIA data
- [x] `build_data.py --config-name eia930_featured`
- [x] Output: `data/processed/eia930_featured.parquet` (499,138 rows after lag dropna)

## 1.5 Splits (locked)

- [x] Train ≤ 2023-06-30, val ≤ 2023-12-31, test ≥ 2024-01-01
- [x] Metadata: `data/processed/eia930_featured_meta.json`
- [ ] Rolling-origin CV wired to EIA featured data — **Phase 2** (harness in `safegrid/evaluation/cv.py`)

## Phase 1 acceptance gate

- [x] CLI `safegrid data build` path works end-to-end (via `make.ps1 build-data`)
- [x] Validation report committed path documented
- [x] Dataset card committed
- [x] Weather-station mapping table in dataset card (`docs/DATASET_CARD_eia930_v1.md` § Weather)

---

## Phase 1 sign-off (2026-06-04)

**Status: COMPLETE** — proceed to **Phase 2** (baselines, multiseed, evaluation).

| Criterion | Evidence |
|-----------|----------|
| EIA-930 v1 + featured parquet | 511k / 499k rows, 20 BAs, locked splits |
| Real weather (`temp_f`) | 100% coverage all BAs; −9.9–118.9 °F (LCD, not proxy) |
| Reproducible build | `bulk_csv` + LCD v2; see `docs/DATA_CONNECTIONS.md` |

**Out of scope for Phase 1 (document as limitations):** ERCOT ETL, multi-station NOAA weighting, Dec 2024 bulk gap, rolling CV experiments.
