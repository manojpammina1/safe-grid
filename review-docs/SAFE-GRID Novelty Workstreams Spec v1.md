# SAFE-GRID — Novelty Workstreams Spec (Paper B, EIA-930)

Purpose: the detailed tasks for the three contributions that make Paper B publishable with novelty:

1. **LA — Leakage audit**, measured with numbers.
2. **BR — Public benchmark release.**
3. **CS — Federated-learning findings:** cold-start onboarding, plus a breakdown of the gain into transfer, federation and personalization parts.
4. **LC — Literature check**, which confirms the novelty claims.

**Prerequisite:** v5 Steps 1–3 are complete. That means:

- one canonical checkout;
- Ditto fixed (N1);
- validation-only selection;
- UTC calendar with timestamp-based lags;
- `demand_forecast` removed from default inputs;
- 7 operators (BAs) with real weather;
- data rebuilt through 2026-10;
- splits: train 2022-01-08 → 2023-12-31, validation 2024, holdout H1 = 2025, H2 = 2026-01 → 2026-10 (both sealed).

**Rules (all workstreams):**

- No holdout access before `configs/prereg_b.yaml` is hashed and approved by the author.
- Every number in the paper must come from an output file.
- Never invent IDs, references or values; write UNKNOWN with the reason.
- One commit per task, tests included. Do not push without author approval.

---

## LA — Leakage audit

### LA.0 Goal

Quantify how much input timing inflates reported accuracy and the "beats operator forecast" claim. The audit uses a factorial design, so each source of inflation is separated rather than confounded.

### LA.1 Design: 2 × 3 factorial, plus one lag cell

| Factor | Levels |
|---|---|
| **F1** EIA day-ahead forecast as input | `DF-in` (the current repo setup) · `DF-out` |
| **F2** Weather input | `W-obs`: realized LCD temperature at the target hour, plus `hdh`, `cdh` (oracle) · `W-fcst`: HRRR 12Z forecast issued on day D (see LA.3) · `W-none`: calendar and lags only |
| **Extra cell** | `L-rowshift`: DF-in + W-obs with the **old** row-shift lags. This reproduces the pre-fix pipeline on the new splits and isolates the lag/DST effect. |

That gives 7 cells. The paper's primary cell is **DF-out + W-fcst**. If HRRR cannot be completed, it is DF-out + W-none, and the paper must say so.

**Models in every cell**

- Neural arms (5 seeds): local MLP, pooled MLP, FedAvg, Ditto (fixed).
- Single-seed arms: local LightGBM, pooled LightGBM (with a BA indicator).
- Comparators that don't depend on the cell: seasonal naive 168h, and the EIA forecast as a reference row.

**Hyperparameters:** selected separately per cell, on validation (2024), using the same pre-registered grid. Selection is done before any holdout scoring.

### LA.2 Implementation tasks

| ID | Task | Files | Acceptance |
|---|---|---|---|
| LA.2.1 | Feature tiers as named configs: `configs/tiers/{dfin_wobs,dfin_wfcst,dfin_wnone,dfout_wobs,dfout_wfcst,dfout_wnone,legacy_rowshift}.yaml`. Each lists the allowed columns explicitly (allow-list, not ban-list). | `configs/tiers/`, `safegrid/config/forecast_task.py` | `tests/test_tiers.py`: every tier's resolved features exactly equal its allow-list; `demand_forecast` appears only in `dfin_*`; `temp_f`/`hdh`/`cdh` only in `*_wobs`; `temp_fcst_*` only in `*_wfcst` |
| LA.2.2 | Residual base per tier: in `DF-in` cells the MLP keeps its residual on `demand_forecast` (this reproduces the old setup); in `DF-out` cells the residual is on `demand_lag_168` (pre-registered). | `safegrid/federated/partitions.py`, `fed_residual_mlp.py` | Test: in DF-out cells, base ≠ `demand_forecast` |
| LA.2.3 | `L-rowshift`: keep the old lag function behind `lag_mode: rowshift` (default `timestamp`). | `safegrid/features/lags.py` | Test: both modes give identical values on gap-free data and different values across a DST/gap fixture |
| LA.2.4 | Runner `scripts/run_leakage_audit.py --split val|h1|h2` loops over cells × arms × seeds. It refuses `h1`/`h2` unless the prereg hash and freeze file exist (D18 guard). | new script | Guard test passes |
| LA.2.5 | Outputs per cell: `outputs/leakage/<cell>/<arm>/seed<k>/predictions.parquet` (columns: `ba_id`, `target_utc`, `origin_utc`, `y`, `yhat`), plus `metrics_per_ba.json`. | — | Predictions row count is identical across cells for each BA |

### LA.3 HRRR forecast weather (`W-fcst`)

| ID | Task | Acceptance |
|---|---|---|
| LA.3.1 | **Source.** NOAA HRRR on AWS Open Data. The agent must verify the bucket name (expected `noaa-hrrr-bdp-pds`), the path pattern (expected `hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2`, with `.idx` sidecar files) and the licence/attribution text, and record the URLs in `docs/DATASET_CARD_*`. | Card section written with URLs |
| LA.3.2 | **Download.** Use byte-range requests based on the `.idx` index for the `TMP:2 m above ground` field only. Cycle: **12Z on day D**. Lead hours: whatever covers local D+1 00:00–23:00 for each BA, roughly f12–f43. | Script `scripts/fetch_hrrr.py` is resumable, with MD5/size logged per file |
| LA.3.3 | **Point extraction.** Take the nearest grid cell to each BA's approved station coordinates; optionally the mean of a 3×3 neighbourhood. Store `temp_fcst_f` with `issue_time_utc`, `valid_time_utc`, `lead_h`, `ba_id`, `station_id`. | Spot check of 10 random values against a full GRIB decode (tolerance 0.1 °F) |
| LA.3.4 | **Missing cycles.** Fall back to the **earlier** 06Z cycle on day D only, never a later cycle. Log every fallback. If more than 2% of origins are missing for a BA, report it. | Fallback count table |
| LA.3.5 | **Availability evidence.** Record the S3 `LastModified` of a sample of files (≥ 200 across 2024–2026) to document how long after the cycle each file appears. Report the median and the 99th percentile. If the 99th percentile is after the 24:00 local cutoff for any BA, switch to the 06Z cycle. | Table in the dataset card |
| LA.3.6 | **Features from the forecast:** `temp_fcst_f`, `hdh_fcst`, `cdh_fcst`. Never mix in observed values. | Tier test (LA.2.1) |
| LA.3.7 | **Validity test:** for every row, `issue_time_utc ≤ origin_utc`, and the file's `LastModified` time must also be ≤ the origin (a sample check is acceptable). | `tests/test_hrrr_validity.py` |

### LA.4 Metrics and analysis

**Per BA and cell**

- nMAE (MAE ÷ mean training load).
- MASE against seasonal naive 168h.
- Daily-peak MAE and peak-hour timing error (hours).
- Ratio against the EIA forecast.

**Effects**, as per-BA ratios with the median and BA-bootstrap 95% CI (10,000 resamples):

- **DF effect** = nMAE(DF-in, W) ÷ nMAE(DF-out, W), for each W.
- **Weather-oracle effect** = nMAE(W-obs) ÷ nMAE(W-fcst), for each DF level.
- **Weather-value effect** = nMAE(W-fcst) ÷ nMAE(W-none).
- **Lag effect** = nMAE(L-rowshift) ÷ nMAE(DF-in + W-obs).

**Claim-inflation table.** For each cell, recompute the headline "% better than the EIA forecast" in three ways: the pooled-MAE way (the old method), the median per-BA way, and the number of BAs where the model beats the EIA forecast. This shows exactly how the old 25.3% claim changes.

**EIA forecast quality flags (D11).** Report all of the above with and without flagged BA-days.

**Outputs**

- `outputs/leakage/tables/leakage_ladder.csv`, `effects.csv`, `claim_inflation.csv`.
- `figures/leakage_waterfall.pdf`: median nMAE for the best arm, from `dfin_wobs` down to `dfout_wnone`.
- `figures/per_ba_ratio_vs_df.pdf`.

### LA.5 Acceptance

- [ ] All 7 cells run on validation; 5 seeds for neural arms.
- [ ] HRRR validity tests pass, or `W-fcst` is dropped and the dataset card documents why.
- [ ] Effects table with confidence intervals; claim-inflation table.
- [ ] Holdout scoring happens only after the prereg is approved, in one pass.

---

## BR — Public benchmark release

### BR.0 Goal

A citable, versioned benchmark that others can score against: data, protocol, baselines and a scorer, released with a DOI.

Working name: `SAFE-GRID-DA20`. **[AUTHOR]** chooses the final name.

### BR.1 Release contents

| Component | Spec |
|---|---|
| `data/` | One parquet per split (`train`, `val`, `h1_2025`, `h2_2026`). Columns: `ba_id`, `target_utc`, `target_local`, `tz`, `demand_mw`, `demand_flag` (missing/imputed/outlier), `eia_df_mw` (comparator only, with a published-time note), `temp_obs_f` (oracle), `temp_fcst_f`, `fcst_issue_utc`, `fcst_lead_h`, calendar/holiday columns. No engineered lags: users build their own from the origin index. |
| `origins/` | `origins.parquet`: one row per (BA, origin_utc), with the 24 target timestamps and the latest demand timestamp allowed at that origin (publication lag rule). |
| `protocol.yaml` | Task definition, cutoff, publication lag, allowed inputs per track (**Track A:** no weather; **Track B:** forecast weather; **Track O:** oracle, upper bound only), metrics, aggregation rules. |
| `baselines/` | Predictions and metrics for every arm in LA and CS (cell `dfout_*`), plus seasonal naive and the EIA forecast. |
| `safegrid_bench/` | A small pip-installable scorer: `safegrid-bench validate preds.parquet` checks the schema, coverage and that no target falls outside the origins file; `safegrid-bench score preds.parquet --split h1_2025` gives per-BA nMAE, MASE, peak metrics, the medians and the harm share against the local LightGBM baseline. |
| `DATASHEET.md` | Motivation, composition, collection, preprocessing, uses, distribution, maintenance (datasheet-style structure). Includes the weather station table, the HRRR availability evidence, the EIA forecast caveats, the BA exclusion rule and known data issues (FPC forecast anomaly, SWPP/SRP findings). |
| `LICENSES.md` | Per-source terms: EIA-930 (U.S. Government work), NOAA LCD and HRRR (NOAA open-data terms; attribution text). Code licence (author choice). **[AUTHOR]** approves. |
| `CHECKSUMS.sha256` | For every file |
| `CITATION.cff` | Author list **[AUTHOR]**, DOI once issued |

### BR.2 Tasks

| ID | Task | Acceptance |
|---|---|---|
| BR.2.1 | `scripts/export_benchmark.py` builds the release from the processed data. It must be deterministic: running it twice gives identical checksums. | Checksum equality test |
| BR.2.2 | Scorer package plus tests: a known toy prediction gives known metrics; a malformed file fails validation with a clear message. | `tests/test_bench_scorer.py` |
| BR.2.3 | **Reproducibility check:** in a fresh virtual environment with only the release files, `safegrid-bench score baselines/local_lgbm_h1.parquet` reproduces the paper's table values exactly. | Log attached to the PR |
| BR.2.4 | Size check. If the parquet files exceed the archive limit, split them by year. | Size table |
| BR.2.5 | Write the datasheet and licences. | Author sign-off |
| BR.2.6 | Zenodo deposit as a **draft** only (reserve the DOI). Publish only after author and repo-owner (`sai-kalyani-22`) consent. | DOI reserved; not public until approved |

### BR.3 Holdout handling

- 2025 and 2026 stayed sealed during development. This is documented with the prereg hash and its timestamp.
- Release all splits openly, with these documented in the datasheet: the date the holdout was first scored, the commit hash and the prereg hash.
- Recommend that future users treat `h2_2026` as their test split and do model selection on `val`.

### BR.4 Acceptance

- [ ] Scorer reproduces all paper benchmark numbers from the release files alone.
- [ ] Datasheet, licences and checksums complete.
- [ ] DOI reserved; publication pending consent.

---

## CS — Federated-learning findings

### CS.0 Questions

1. **Cold start:** for a BA with limited history, does federated or pooled transfer beat local training, and how many BAs does it harm?
2. **Breakdown:** how much of any gain is due to transfer (sharing at all), how much is lost by federating instead of pooling, and how much personalization recovers?

### CS.1 Design

- **Tier:** the primary LA cell (DF-out + W-fcst, or W-none if HRRR fails).
- **Targets:** all 20 BAs, leave-one-BA-out. **Donors:** the other 19.
- **Target history k** ∈ {30, 90, 365} days, taken immediately before the onboarding date. Demand is limited to the publication-lag rule.
- **Onboarding dates:**
  - selection: 2024-01-01, 2024-04-01, 2024-07-01, 2024-10-01 (validation);
  - scoring: the same calendar dates in 2025 (H1), then 2026-01-01, 2026-04-01, 2026-07-01 (H2; H2 runs to 2026-10 only).
- **Scoring window:** the 56 days from each onboarding date, without refitting. Each BA gets about 4 × 56 = 224 forecast days per k on H1.
- **Donor training:** on donor data from the start of the data up to the onboarding date. A fresh donor model is trained for each (target, onboarding date), so the target never appears in donor training. That is 20 × 4 = 80 donor fits per arm per split.
- **Seeds:** 3 for cold start, to keep compute bounded (estimate below); 5 for the full-history E1.

### CS.2 Arms (exact definitions)

| Arm | Definition |
|---|---|
| `local_lgbm` | LightGBM on the target's k days only. Leaves and minimum leaf size are chosen on the validation-year onboarding dates (a pooled rule across targets, not per target). |
| `local_mlp` | MLP on the target's k days; fixed epochs chosen on validation dates; no target validation split. |
| `pool_zs` | MLP trained centrally on the 19 donors; zero-shot on the target (per-BA normalization uses the target's k days). |
| `pool_ft` | `pool_zs` fine-tuned on the target's k days; epochs and learning rate fixed from validation dates. |
| `fed_zs` | FedAvg on the 19 donors (same rounds and epochs as E1); zero-shot. |
| `fed_ft` | `fed_zs` fine-tuned exactly like `pool_ft`. |
| `fed_prox_ft` | `fed_zs` fine-tuned with loss + (λ/2)‖v − w_fed‖² ("Ditto-style, frozen federation"); λ ∈ {0.01, 0.1, 1} chosen on validation dates. |
| `ditto_join` | The target joins the federation for R = 5 extra rounds with the 19 donors, using the corrected Ditto (N1). The target's personal model is evaluated. |
| `avg_local_fed` | Mean of `local_lgbm` and `fed_ft` forecasts (a pre-registered combination). |
| `seasonal_naive` | 168h |
| `eia_df` | Reference row only |

**Byte accounting per arm**

- Donor pretraining traffic (rounds × donors × 2 × model bytes).
- Incremental onboarding traffic: `*_zs` and `*_ft` = 1 download; `ditto_join` = R × 2 × model bytes.
- Pooled arms: report "raw data centralised" (rows and bytes of the donor data) instead of model traffic.

### CS.3 Breakdown (per BA, per k, per onboarding date; then medians)

- **Transfer gain** TG = nMAE(`local_best`) ÷ nMAE(`pool_ft`), where `local_best` = `local_lgbm` (pre-registered; switch to `local_mlp` only if it is better by more than 2% on validation, and record the switch in the prereg).
- **Federation cost** FC = nMAE(`fed_ft`) ÷ nMAE(`pool_ft`).
- **Personalization effect** PE = nMAE(`fed_ft`) ÷ nMAE(best of `fed_prox_ft`, `ditto_join`).
- **Net federated benefit** NFB = nMAE(`local_best`) ÷ nMAE(best federated arm). This equals TG ÷ FC × PE only when the best federated arm is the personalized one; report NFB directly.
- For each quantity, report the median, BA-bootstrap 95% CI, and the **harm share** (BAs with ratio < 0.98 for the gain quantities, i.e. harmed).

### CS.4 Pre-registered criteria (in `prereg_b.yaml`)

- **H2 (cold start), at k = 30 and k = 90:**
  - median `local_best` ÷ best federated arm ≥ 1.05 (i.e., at least 5% better);
  - lower CI bound > 1.00;
  - harm share ≤ 4 of 20.
- **H3 (federation cost):** median FC ≤ 1.03; upper CI < 1.05.
- **Descriptive (no pass/fail):** k = 365 results; per-BA characteristics against NFB (history length, mean load, load volatility, climate distance to donors).
- **Multiplicity:** Holm across H2@30, H2@90 and H3 (plus H1 from E1).

### CS.5 Implementation tasks

| ID | Task | Acceptance |
|---|---|---|
| CS.5.1 | `safegrid/federated/cold_start.py`: builds (target, k, onboarding date) splits; donor set = all BAs minus the target; target windows respect the publication lag. | Test: the target never appears in donor arrays; the target history length is exactly k days (or flagged if data is missing) |
| CS.5.2 | Fine-tune utility with a fixed budget and an optional proximal term. | Unit test: λ → ∞ leaves weights ≈ initial |
| CS.5.3 | `ditto_join` using the corrected Ditto loop, with the target added as client 20. | Test: the target's personal model differs from the global; donors continue to train |
| CS.5.4 | Runner `scripts/run_cold_start.py --split val|h1|h2 --seeds 3`, with the holdout guard. Caches donor models per (target, onboarding date, seed, arm) so all k values reuse the same donor model. | Guard test; cache hit log |
| CS.5.5 | Analysis `scripts/analyze_cold_start.py`: breakdown, bootstrap, harm share, Holm. | Unit test of the bootstrap and Holm on toy data |
| CS.5.6 | Outputs: `outputs/cold_start/<split>/per_ba.csv`, `decomposition.csv`, `bytes.csv`; figures `ratio_vs_k.pdf`, `harm_share.pdf`, `decomposition_bars.pdf`. | — |

### CS.6 Compute estimate

This is extrapolated from the audit (5-seed FedAvg ≈ 8 min, Ditto ≈ 10.5 min, both on CPU, full-history 20 BAs). It is an estimate; record actual times.

- Donor FedAvg: 80 fits × 3 seeds ≈ 240 runs × about 1.5 min ≈ **6 h** per split.
- Ditto-join adds about 25%.
- Pooled MLP and LightGBM: minutes.
- Validation plus H1 plus H2: roughly **1.5–2 days** of machine time. GPU and running BAs in parallel may reduce this.

### CS.7 Smallest first run (gate)

- **Setup:** validation onboarding date 2024-04-01 only; k = 30; 1 seed. Arms: `local_lgbm`, `pool_ft`, `fed_ft`, `fed_prox_ft`. Under 1 hour.
- **Continue** if `pool_ft` beats `local_lgbm` by ≥ 5% median in ≥ 12 of 20 BAs.
- **Otherwise** still run full CS on validation for the paper's negative result, but **[AUTHOR]** decides whether CS stays a headline contribution or moves to a secondary section.

---

## LC — Literature check (confirms the novelty claims)

### LC.0 Goal

Establish, with papers actually read, whether LA, BR and CS are new at the level of grid operators. If they are not, adjust the claims before writing.

### LC.1 Search protocol

**Sources** (record the date and hit count for each query):

- Scopus or Web of Science, if institutional access is available;
- IEEE Xplore, ScienceDirect, arXiv;
- Google Scholar, first 100 results per query;
- Semantic Scholar API.

**Date range:** 2017–2026.

**Queries** (adapt syntax per database):

1. ("federated learning") AND ("load forecasting" OR "demand forecasting" OR "electricity consumption")
2. ("personalized federated" OR "Ditto" OR "FedProx" OR "personalization") AND ("load forecasting")
3. ("cold start" OR "few-shot" OR "limited history" OR "transfer learning" OR "new client" OR "unseen client") AND ("load forecasting" OR "energy prediction")
4. ("balancing authority" OR "EIA-930" OR "system load" OR "ISO" OR "utility-level") AND ("forecast")
5. ("data leakage" OR "look-ahead" OR "forecast-time" OR "ex-ante" OR "ex-post" OR "weather forecast" OR "perfect weather" OR "actual weather") AND ("load forecasting")
6. ("benchmark" OR "dataset") AND ("day-ahead load forecasting")
7. ("foundation model" OR "zero-shot" OR "Chronos" OR "TimesFM" OR "Moirai") AND ("load forecasting")
8. ("global model" OR "cross-learning" OR "pooled") AND ("load forecasting" OR "time series")

**Seed papers to verify and include:** read each and record its DOI; drop any that cannot be verified.

- Sarker et al. 2024, *Intelligent Systems with Applications* 23, 200422.
- McMahan et al. 2017 (FedAvg).
- Li et al. 2021 (Ditto, ICML).
- Montero-Manso & Hyndman 2021, *International Journal of Forecasting* 37(4).
- Emami et al. 2023 (BuildingsBench, NeurIPS Datasets & Benchmarks).
- "Federated Transfer Learning for cold-start building energy prediction under data scarcity and privacy constraints" (ScienceDirect, 2026).
- "Initialization Is Critical: Advancing Federated Short-Term Load Forecasting under Load Heterogeneity via Model Initialization" (arXiv 2608.27791).
- "Addressing Heterogeneity in Federated Load Forecasting with Personalization Layers" (arXiv 2404.01517).
- "Privacy-preserving knowledge sharing for few-shot building energy prediction: A federated learning approach".
- Fekri et al. 2023, *International Journal of Electrical Power & Energy Systems* 153.
- Hyndman & Koehler 2006; Tashman 2000.

**Inclusion:** peer-reviewed or arXiv; electricity load or energy forecasting; reports an FL, transfer or pooled method, **or** discusses weather or input timing in load-forecast evaluation, **or** releases a load-forecast benchmark.

**Screening log:** PRISMA-style counts (identified, de-duplicated, screened by title/abstract, full text read, included), in `lit_review/screening_log.csv`.

### LC.2 Extraction table

`lit_review/extraction.csv`, one row per included paper:

| Column | Values |
|---|---|
| `key`, `doi_or_url`, `year`, `venue` | — |
| `full_text_read` | Y/N. If N, the paper may not support a novelty claim. |
| `level` | household / building / feeder / utility / BA / ISO / national |
| `n_clients`, `country`, `data_public` | — |
| `horizon` | e.g., day-ahead, 1 h |
| `weather_input` | realized / forecast / none / unclear |
| `operator_forecast_as_input` | Y/N/unclear |
| `fl_method` | FedAvg, FedProx, Ditto, personalized layers, … |
| `cold_start_or_new_client` | Y/N |
| `per_client_harm_reported` | Y/N |
| `transfer_vs_federation_separated` | Y/N |
| `comm_bytes_reported` | Y/N |
| `benchmark_or_code_released` | Y/N, with link |
| `notes` | Closest overlap with LA, BR or CS |

### LC.3 Novelty matrix and decision

- `lit_review/novelty_matrix.md`: our claims (LA, BR, CS-cold-start, CS-breakdown) against the 10 closest papers. Each cell is ✓ (already done), partial, or ✗ (not done), with a quote and page number for each ✓ or partial.
- **Decision rules**, written before the review is finalized:
  - If any paper does BA- or utility-level cold-start FL with forecast-time-valid weather, CS must be reframed as a replication or extension, citing it.
  - If any paper already quantifies realized-vs-forecast weather inflation for system-level load, LA is reframed as "at BA scale with FL arms", citing it.
  - Otherwise the claims stand as worded.
- **Output:** a short `lit_review/claims_final.md` with the exact claim sentences allowed in the abstract and introduction.

### LC.4 References

- `paper/references.bib` contains only verified entries.
- `lit_review/references_verification.csv` records, per entry: key, DOI/URL, the date checked, whether metadata matched (authors, year, title, venue), and whether the full text was read.
- Acceptance: 100% verified; at least 30 included papers in the extraction table; the novelty matrix complete.

---

## Order, dependencies, effort (estimates)

| Order | Work | Depends on | Effort |
|---|---|---|---|
| 1 | LC.1–LC.3, started immediately (no code needed) | — | 3–5 days, in parallel with the rest |
| 2 | LA.2.1–LA.2.5 (tiers, runner) | v5 Steps 1–3 | 2 days |
| 3 | LA.3 HRRR pipeline | v5 Step 3 | 2–4 days |
| 4 | CS.5.1–CS.5.3, then the CS.7 gate | v5 Steps 1–3 | 2–3 days |
| 5 | LA and CS on validation; selection frozen | 2–4 | 2 days of machine time |
| 6 | `prereg_b.yaml` written, hashed and approved by **[AUTHOR]** | 5, LC.3 | ½ day |
| 7 | H1 scoring (one pass), then H2 | 6 | 2 days of machine time |
| 8 | BR.2.1–BR.2.5 export, scorer, datasheet | 7 | 2–3 days |
| 9 | BR.2.6 DOI draft; publish after consent | 8, **[AUTHOR]** / owner | — |

## Definition of done (novelty workstreams)

- [ ] Leakage ladder, effects and claim-inflation tables, computed on H1 with confidence intervals.
- [ ] Cold-start and breakdown tables at k = 30/90/365 with harm shares; pre-registered hypotheses evaluated with Holm.
- [ ] Benchmark release reproduces every paper benchmark number via the scorer; DOI reserved.
- [ ] Novelty matrix completed from full-text reading; abstract claims limited to `claims_final.md`.

---

## Agent brief (paste)

```text
Read in C:\niw\safe-grid: "SAFE-GRID Novelty Workstreams Spec v1.md" (this task), "SAFE-GRID Verification of 27e8e81 and Plan v5.md", "SAFE-GRID Final Plan v4.md".
Precondition: confirm v5 Steps 1–3 are complete; if not, stop and list what is missing.
Start LC.1–LC.2 now (literature search and extraction; record queries, dates, counts; read full texts; never cite unverified papers).
In parallel, implement LA.2.1–LA.2.5 and CS.5.1–CS.5.3 with tests, then run the CS.7 gate and the LA cells on VALIDATION ONLY.
Do not touch 2025/2026 data until prereg_b.yaml is approved by the author.
Report: commits, tests (counts), gate results (per-BA table), HRRR feasibility findings (LA.3.1, LA.3.5), literature screening counts and the 10 closest papers with one-line overlap notes.
Never invent IDs, references or values; write UNKNOWN with the reason. Do not push.
```
