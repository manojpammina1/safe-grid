# SAFE-GRID — Final Plan v4 (after the local audit)

Supersedes the "next steps" in v3 where they conflict. The v3 issue list (C1–C11, D1–D13) still applies unless changed below.
Basis: the dev agent's audit of the working checkout on 2026-11-09, plus my review of the code in `C:\niw\safe-grid\codebase\SAFE-GRID`.

---

## 0. Key correction: which checkout is the real one

The audit ran on `C:\Users\manoj\Desktop\Freevidya\SAFE-GRID` because `C:\niw\safe-grid\codebase\SAFE-GRID` was not found from the agent's session. **That Desktop checkout is the only complete copy.** It is the only copy containing:

- the daily-paper code `legacy/v1_code/publication/` (untracked);
- the run bundle `outputs/publication/daily-replication-v1/` (git-ignored);
- `data/processed/eia930_featured.parquet`, `logs/`, and all `outputs/` predictions;
- 2 modified tracked files (`pyproject.toml`, `safegrid/cli.py`: pilot CLI) and 4 untracked entries.

The copy in `C:\niw\safe-grid\codebase` lacks all of these. **Use the Desktop checkout as the source of truth** and consolidate it first (Task 0). Nothing can be ignored there until Task 0 is done.

---

## 1. Facts now established (from the audit)

| Topic | Fact | Effect on plan |
|---|---|---|
| Environment | Python 3.11.9, torch 2.6.0+cu124, LightGBM 4.6.0, flwr 1.30.0, RTX 2080 SUPER, 573 GiB free | Ready to run |
| Tests | 88 pass, 1 fail (`test_phase0_sample_1mo_multiseed_integration`: `predict_quantiles()` got unexpected `target_col`). The test also overwrote an ignored output manifest. | Fix the signature; tests must write only to `tmp_path` |
| Repo | Private GitHub repo `sai-kalyani-22/SAFE-GRID`; no `.gitattributes` | Owner consent is needed before public release / DOI |
| Paper A code | Found, untracked; manifest records base commit `944f9de` and source hashes | Commit it now (Task 0) |
| 2025 data | PUDL raw archive Zenodo 23856424 (v99.0.0, 2026-11-01) covers through Oct 2026, including `eia930-2025half1/2.zip`. EIA six-month balance CSVs for 2025 H1 and H2 return HTTP 200. Per-BA completeness for 2025 not yet audited. | A sealed 2025 holdout is possible |
| EIA forecast (DF) | Filed by 7 a.m. ET on D+1; publicly "typically available by 11:00 a.m. eastern time" on the forecast day (EIA Grid Monitor "about" page) | **DF is not available at an end-of-D cutoff → remove it as a model input.** Keep it only as a comparator. |
| Hourly demand | "typically available one hour after the end of the operating hour" | Demand through 23:00 on D is usable at a 24:00 D cutoff |
| Weather proxy | BPAT, CPLE, LGEE, NEVP, PSCO, SRP are 100% seasonal-sine proxy; DUK is 78.76% proxy | 7 of 20 BAs have fake weather; all current results are affected |
| Weather lag | `temp_lag_24 = out[temp_col].shift(24)` without BA grouping | Cross-BA contamination is possible; fix |
| LCD time | LCD is in local standard time (no DST); joined directly to EIA local prevailing time; the Global Hourly fallback uses UTC clock values | Misaligned by 1 h (LCD, during DST) or by 5–8 h (fallback rows) |
| Ditto | Personal model not reloaded across rounds; the **personalized** parameters are returned for aggregation | **The current "Ditto" is not Ditto**; its 567 MWh result is invalid |
| Budgets | Local/pooled MLP: 3 epochs. FedAvg: 30. Ditto: 30 + 10 | Confirms C4 |
| Selection | `tune_fl_hparams.py` uses `split="test"`; no validation early stopping anywhere | Confirms C3 |
| Chronos / N-HiTS | Position-based alignment across gaps; flat-value fallbacks on exceptions; cause of the poor MAE unknown | Fix after D2 or drop |
| NWP archives | NOAA HRRR on AWS (3 km, hourly cycles; 00/06/12/18Z runs to 48 h, 2014–present, NOAA open data); NCEP GFS 0.25° via NSF NCAR GDEX d084001 (CC BY 4.0) | A forecast-time-valid weather tier (T1) is feasible |
| Compute | LightGBM 20-BA run ≈ 21 s; 5-seed FedAvg ≈ 8 min, Ditto ≈ 10.5 min (CPU); warm data rebuild ≈ 30 s | The full experiment matrix including cold start is affordable (hours, not days) |

---

## 2. Recommended order

1. **Task 0 — consolidate the repository** (½ day).
2. **Paper A** — finish with Plan v2 (code now exists). Short path to a submission.
3. **Paper B** — code fixes, then the sealed 2025 holdout. Runs in parallel with Paper A writing once Task 0 is done.

**[AUTHOR]** may reverse 2 and 3. Paper B is the stronger contribution; Paper A is closer to done.

---

## 3. Task 0 — consolidate (do before anything else)

| ID | Task | Acceptance |
|---|---|---|
| T0.1 | Back up the full Desktop folder (zip, including `outputs/`, `data/`, `logs/`) to a dated archive outside the repo | Archive exists with its SHA-256 recorded |
| T0.2 | Create branch `paper-a-daily`; commit `legacy/v1_code/publication/` exactly as is. Verify its file hashes equal the "source hashes" in `outputs/publication/daily-replication-v1/manifest.json` before committing. | Hash table in the commit message; all match |
| T0.3 | Commit or shelve the pilot CLI changes on a separate branch `pilot-cli` (not part of either paper) | `1.0.0` working tree clean except line endings |
| T0.4 | Add `.gitattributes` (`* text=auto eol=lf`, `*.docx binary`, `*.parquet binary`); run `git add --renormalize .` in its own commit | `git status` clean |
| T0.5 | Fix the failing test (`EmpiricalResidualQuantileWrapper.predict_quantiles` signature vs `safegrid/training/trainer.py:112`). Make all tests write to `tmp_path` only. | `pytest -q`: all pass; no files under `outputs/` touched (check mtimes) |
| T0.6 | Decide the canonical location: delete or refresh the stale copy in `C:\niw\safe-grid\codebase` so only one checkout is used | **[AUTHOR]** confirms |
| T0.7 | **[AUTHOR]** Confirm repo ownership and authorship with the GitHub owner (`sai-kalyani-22`) and consent to a future public release | Written confirmation |

---

## 4. Paper A — daily re-evaluation

Follow **Plan v2** (`SAFE-GRID Dev and Experiment Plan v2.md`) as written, with these updates:

- S1 is resolved: the code is `legacy/v1_code/publication/` on branch `paper-a-daily`; the outputs are in `outputs/publication/daily-replication-v1/`.
- S4: rerun `evaluate.py` on the v1 bundle and reproduce all 167 groups exactly before any new work.
- Archive the v1 bundle (predictions, manifest, checkpoints) to the DOI deposit in D3. It cannot live in git (ignored, and large).
- Everything else (A1–A4, B1–B4, C1–C5, D1–D4, E1–E2) is unchanged.

---

## 5. Paper B — EIA-930 hourly study

### 5.1 Locked design decisions (resolved by the audit)

**Data**
- Rebuild from PUDL raw Zenodo **23856424** (record the version and MD5s), period 2022-01-01 → 2026-10-31.
- Move the pin from `ZENODO_RECORD_ID = 14252683` and `BULK_ARCHIVE_END` into config.
- Audit per-BA hourly completeness for 2025 and 2026; exclude a BA only by a pre-registered rule (e.g., > 5% missing hours in any split).

**Splits**

| Split | Period | Use |
|---|---|---|
| Train | 2022-01-08 → 2023-12-31 | Fitting |
| Validation | 2024-01-01 → 2024-12-31 | All selection. This was the old test; it is reused here only for selection, which is legitimate. |
| **Holdout H1** | **2025-01-01 → 2025-12-31** | **Sealed**; scored once |
| Holdout H2 (robustness) | 2026-01-01 → 2026-10-31 | Sealed; scored once, after H1 |

**Forecast origin**
- 24:00 local prevailing time at the end of day D; targets are the 24 local hours of D+1.
- Demand is usable through hour-ending 24:00 of D (published about 1 h after each hour). Sensitivity run with a 6 h publication lag.
- Lags are computed **relative to the origin and target**, by timestamp, on a UTC-reindexed calendar.

**Inputs by tier**
- **T0:** calendar, holidays, demand lags available at the origin.
- **T1:** T0 + HRRR 2 m temperature forecast from the **12Z cycle on day D**, sampled at each BA's station coordinates (leads ≈ 12–43 h cover all CONUS D+1 local hours within the 48 h range). The cycle's issue time is about 7–8 a.m. ET on D, so its public availability by end of D is comfortably plausible. **[Not verified]**: the agent must document the observed HRRR availability latency.
- **T-oracle:** T0 + realized LCD temperature (upper bound only; label it in every table).
- `demand_forecast` is **not an input in any tier**.

**Comparator**
- EIA day-ahead forecast as a reference row, labelled: "filed by the operator by 7 a.m. ET on D+1; may use information after our cutoff".
- Report per-BA results with and without DF data-quality flags (D11).

**Weather stations** (dev-agent suggestions; **[AUTHOR]** approves)

| BA | Station |
|---|---|
| BPAT | Portland Intl (USW00024229) |
| CPLE | Raleigh–Durham (USW00013722) |
| LGEE | Louisville (USW00093821) |
| NEVP | Las Vegas (USW00023169) |
| PSCO | Denver Intl (USW00003017) |
| SRP | Phoenix Sky Harbor (USW00023183, shared with AZPS; acceptable, but note it) |

- Fix DUK coverage: find why only 5,473 of 25,557 hours matched; choose a station with complete coverage if needed.
- Set `allow_proxy_fallback=False` everywhere and fail the build on any proxy fill.

### 5.2 Code fixes

v3 tasks D1–D13 apply, with these changes and additions:

| ID | Fix | Acceptance test |
|---|---|---|
| D2' | UTC-indexed complete hourly calendar per BA. Convert EIA local end-of-hour to UTC using each BA's IANA time zone (resolves DST duplicates without dropping rows). Missing hours stay NaN and are flagged. Lags by timestamp offset. | DST and gap tests: `lag_24h(t) == y(t − 24h)` or NaN |
| D3' | Weather join in UTC: LCD LST → UTC using a fixed standard-time offset per station; Global Hourly already UTC. Group `temp_lag_24` by BA. Forward fill only (≤ 3 h). | Test: no cross-BA values; known-hour spot check against the raw LCD file |
| D4' | Add tier T1: an HRRR extractor (byte-range download of `TMP:2 m above ground` from the 12Z cycle, AWS `noaa-hrrr-bdp-pds` **[agent verifies bucket name]**), sampled at station lat/lon, stored as `temp_fcst_f` with `issue_time` and `lead_h` columns. A library such as Herbie may help **[verify licence and maintenance before use]**. | Test: every T1 value has `issue_time ≤ origin` |
| D5' | Remove `demand_forecast` from all model inputs. Base the residual MLP on `demand_lag_168` (seasonal naive) or on a T0 LightGBM-free baseline; pre-register which. | Test: no tier's feature list contains `demand_forecast` |
| **D14** | **Rewrite Ditto correctly** (Li et al., ICML 2021): each client keeps a persistent personal model v_k across rounds. In each round, (1) update the global copy w on local data and return **w's** update for aggregation; (2) update v_k with loss + (λ/2)‖v_k − w‖². Evaluate v_k. Select λ on validation from {0.01, 0.1, 1}. | Unit test: v_k persists across rounds; aggregated params ≠ personal params; λ→∞ makes v_k ≈ w |
| D15 | Fix Chronos and N-HiTS alignment (timestamp-matched after D2'); remove silent flat fallbacks (fail loudly, count exceptions). Sanity gate: each must beat seasonal naive on validation, or it is dropped. | Exception count = 0; gate result logged |
| D16 | All tuning and selection on validation (2024). Delete or rewrite `tune_fl_hparams.py`; replace `_score` with validation median per-BA nMAE. Early stopping or round selection on validation for every neural arm. | Test: the holdout arrays can be replaced with NaN and the selection pipeline still completes |
| D17 | Matched budgets: local and pooled MLPs get the same maximum epochs as FL (rounds × local epochs), with validation early stopping. Report gradient steps per arm. | Budget table generated |
| D18 | Sealing: build holdout arrays only after `prereg_b.yaml` is hashed; a script refuses to score H1 if the prereg hash or freeze file is missing, and H2 before H1 is complete | Test of the guard |

### 5.3 Experiments

**E1 — Main benchmark (essential)**
- 20 BAs; tiers T0, T1, T-oracle; 5 seeds for neural arms.
- Arms:
  - seasonal naive 168h;
  - last-day profile (same hour on D);
  - EIA DF (reference);
  - local LightGBM;
  - pooled LightGBM with BA indicator;
  - local MLP;
  - pooled (centralized) MLP;
  - FedAvg;
  - FedProx;
  - Ditto (D14);
  - Local + Ditto average;
  - N-HiTS and Chronos only if they pass D15.

**E2 — Cold start (essential for the "when FL helps" claim)**
- Leave-one-BA-out: 20 targets.
- Target history k ∈ {30, 90, 365} days before each onboarding date.
- Onboarding dates: 1 Jan, 1 Apr, 1 Jul, 1 Oct of the holdout year; score the next 56 days without refitting.
- Donors train on data up to each onboarding date.
- Arms:
  - local LightGBM;
  - local MLP;
  - pooled-donor MLP, zero-shot and fine-tuned;
  - FedAvg-donor, zero-shot and fine-tuned;
  - Ditto-style proximal fine-tune (frozen federation);
  - Ditto with the target joining for R rounds;
  - Local + FL average.
- Hyperparameters chosen by the same protocol on 2024 onboarding dates (validation).

**E3 — Communication (strengthening)**
- Bytes for donor pretraining, the incremental cost of onboarding one BA, and per round.
- Compression only if E1 shows FL is competitive (5 seeds, validation-selected).

**Removed from Paper B:** DP, economic value, and "privacy-preserving" claims (the data are public; frame the federation as a simulation).

### 5.4 Smallest first run (gate, on validation 2024 only)

- **Setup:** tier T0, 1 seed. Arms: seasonal naive, local LightGBM, local MLP, pooled MLP, FedAvg, Ditto (D14).
- **Expected time:** under 1 hour on this machine.
- **Proceed to full E1/E2** if:
  - Ditto or FedAvg reach a median per-BA validation nMAE within 3% of the best local model; **or**
  - in an E2 pilot (k=30, the 2024-04-01 onboarding date only), pooled-donor fine-tuning beats local LightGBM by ≥ 5% median in ≥ 12 of 20 BAs.
- **If neither holds,** run E1 anyway and write the negative-result version (5.6).

### 5.5 Pre-registered criteria (`configs/prereg_b.yaml`, hashed before H1)

- **H1 (personalized FL, full history, tier T1 or T0 if T1 is unavailable):**
  - Ditto/Local-best median per-BA nMAE ratio ≤ 0.98;
  - BA-bootstrap 95% CI upper bound < 1.00;
  - harm share ≤ 4 of 20.
- **H2 (cold start, k=30 and k=90):**
  - FedAvg-fine-tuned / Local-LightGBM median ratio ≤ 0.95;
  - upper CI < 1.00;
  - harm share ≤ 4 of 20.
- **H3 (federation cost):** FedAvg-fine-tuned vs pooled-donor-fine-tuned median ratio ≤ 1.03; upper CI < 1.05.
- **H4 (descriptive):**
  - per-BA ratio vs the EIA DF for each tier, with and without DF quality flags;
  - no headline percentage unless the median ratio < 1 holds in both H1 and H2.
- **Multiplicity:** Holm across H1, H2@30, H2@90 and H3.
- **"Local-best":** fixed in advance as local LightGBM, unless validation shows the local MLP is better by more than 2% (decided on validation, recorded in the prereg).

### 5.6 Claims by outcome

These are unchanged from v3 §4.4. One contribution is now certain whatever the FL outcome: **a leakage audit**. Show how the results change from the current setup (realized weather + EIA DF input) to T-oracle, then to T1, then to T0.

---

## 6. Updated author decisions

| # | Decision | Status |
|---|---|---|
| 1 | Canonical checkout = Desktop `Freevidya\SAFE-GRID` (Task 0) | Needed |
| 2 | Paper order (A first, recommended) | Needed |
| 3 | Approve the weather stations in 5.1 (+ DUK replacement) | Needed |
| 4 | Approve the splits and the T1 (HRRR 12Z) design | Needed |
| 5 | Repo owner consent / authorship (`sai-kalyani-22`) | Needed |
| 6 | Venue for each paper; employer publication review | Needed |
| 7 | Approve `prereg_b.yaml` before H1 is scored | Later |

---

## 7. Agent brief (paste to the dev agent)

```text
Work in C:\Users\manoj\Desktop\Freevidya\SAFE-GRID (the canonical checkout).
Read "SAFE-GRID Final Plan v4.md", "SAFE-GRID Codebase Review and Plan v3.md" and "SAFE-GRID Dev and Experiment Plan v2.md" in C:\niw\safe-grid.
Execute Task 0 (T0.1–T0.5) now. Stop and report before T0.6/T0.7 (author decisions).
Then, on branch paper-a-daily, execute Plan v2 steps S4 and A1–A4 (analysis only, no training) and report the tables.
Rules: no edits to existing result files; no test-split access in any selection; never invent values; report every command and its output summary; commit with clear messages; do not push to GitHub.
Report: what was done, file paths, test results, any hash mismatches, and blockers.
```

After that report, the next brief covers Paper A B1–B4 and Paper B D2'–D18.
