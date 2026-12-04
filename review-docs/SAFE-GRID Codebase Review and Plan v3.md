# SAFE-GRID — Codebase Review and Next-Step Plan (v3)

Reviewed: `C:\niw\safe-grid\codebase\SAFE-GRID` (branch `1.0.0`, HEAD `944f9de`), read-only, on 2026-11-09.
Companion files in `C:\niw\safe-grid`: `SAFE-GRID EIA-930 per-BA analysis.csv` (computed from the committed result JSONs), the two earlier plans.

Labels: **[Fact]** = checked in code/results (file given). **[Inference]** = my interpretation. **[Not verified]** = could not check (no data, no predictions, no torch/lightgbm in the review environment; access to `C:\Users\manoj\Desktop\Freevidya\SAFE-GRID` was declined).

---

## 0. What this repository is — and a correction

- **[Fact]** This repo is the **hourly EIA-930 study** (20 balancing authorities (BAs), 2022-01 → 2024-11, test = 2024): LightGBM, N-HiTS, Chronos, FedAvg/FedProx/Ditto MLPs, DP-FedAvg, compression, SHAP, "economic value". Paper draft: `paper/safegrid.tex`, `results/phase7/PAPER_DRAFT.md`. Target noted in `docs/PHASE0_VENUE_SCAN.md`: IEEE Transactions on Smart Grid.
- **Correction to my earlier review:** I said no real EIA-930 results existed. That was based on the verification report's description of a different checkout. This repo does contain full EIA-930 results. The review below replaces that statement.
- **[Fact]** The **daily three-dataset replication** used in manuscript `01 SAFE-GRID Revised Clean Manuscript.docx` is **not in this repo**: no `legacy/v1_code/publication/`, no `outputs/publication/daily-replication-v1/` on any branch (`1.0.0`, `main`, `origin/first-push`). `docs/MANUSCRIPT_CORRECTIONS.md` says the CNN-GRU-Attention model "was never implemented or run" here (`safegrid/models/cga.py` is a stub).
- **Consequence:** there are two papers with two code lineages. The daily paper cannot be submitted until its code and run bundle are located and archived (§3).

## 1. Verdict

| Paper | Status | Main blocker |
|---|---|---|
| **A. Daily re-evaluation** (manuscript 01) | Not submittable yet | Code and run bundle not in this repo; contribution is thin |
| **B. EIA-930 hourly FL study** (this repo) | Not submittable; **stronger potential** | Forecast-time leakage (realized weather; EIA forecast as input), hyperparameters tuned on the 2024 test set, unequal training budgets, broken DP/deep-baseline numbers, invalid economic value |

**Recommendation [Inference]:** make **Paper B** the main paper once the critical issues below are fixed. It answers the research question you proposed (when FL helps BAs). It has 20 clients, an operator comparator and harm reporting, and it is not a duplicate of Sarker et al. Paper A can follow as a short reproducibility note if its code is found. **[AUTHOR]** decides.

---

## 2. Paper B — code and results review

### 2.1 What is good

- Locked day-ahead task with banned near-term features, plus a test (`configs/forecast_task.yaml`, `safegrid/config/forecast_task.py`, `tests/test_forecast_task.py`). The earlier 270 MWh leak result was withdrawn and documented (`docs/FORECAST_TASK.md`).
- Public-domain, checksummed source (PUDL Zenodo 14252683), dataset card, run manifests, 28 test files, 5-seed runs for the main FL arms.
- Personalized FL (Ditto), a published operator forecast comparator, and per-BA metrics already exist.

### 2.2 Critical issues (must fix before any submission)

**C1. Realized weather used as a day-ahead input — leakage. [Fact]**
`temp_f`, `hdh`, `cdh` at the target hour are allowed inputs (`configs/forecast_task.yaml`). `temp_f` is **observed** NCEI LCD temperature (`docs/DATASET_CARD_eia930_v1.md`; `safegrid/data/noaa.py`). At the end of day D, the temperature for D+1 is not known. Every headline model is therefore an oracle-weather model. Small gaps are also filled by linear interpolation, which uses later values (`noaa.py`, `interpolate(limit=max_gap_hours)`).

**C2. EIA day-ahead forecast (`demand_forecast`) used as an input — availability not established. [Fact + Not verified]**
All models use it: the MLP is a residual on it (`base_forecast: demand_forecast`) and it is the top SHAP feature (`results/phase6`). Whether a BA's forecast for D+1 is public by the end of D was not documented. You noted EIA says it is typically available by 11 a.m. Eastern on the forecast day; I cannot confirm this. If that is correct, it is not available at the stated cutoff. The headline "beats EIA day-ahead by 25%" is also a model that *corrects* the EIA forecast, not an independent one.

**C3. FL hyperparameters selected on the test set. [Fact]**
`scripts/tune_fl_hparams.py` evaluates every candidate with `evaluate_clients(..., split="test")`. It picks the best by a score that penalizes outcomes where FL or centralized training lose (`_score`: penalties when `cen_mae > local_mae`, when `frac < 0.30`, …). The selected setting (lr 0.01, 3 local epochs, 10 rounds) is the one used by the Ditto and Local 5-seed runs. The 2024 holdout is therefore contaminated for all FL results. No neural arm uses validation for early stopping or round selection, and the compression sweep reports test results directly (`safegrid/federated/compression_runner.py`).

**C4. Unequal training budgets favor FL. [Fact]**
`run_local_baselines` and `run_centralized_mlp` train for `local_epochs` (= 3) epochs in total. The FL arms train 10 rounds × 3 epochs. Ditto adds 10 personal epochs on top (`ditto_local_epochs: 1`, `ditto_lambda: 0.05`). The 2% Ditto-over-Local advantage (below) may simply reflect more training.

**C5. Weather is likely a synthetic sinusoid for 6 of the 20 BAs. [Fact in code; effect Not verified]**
The client BAs are AZPS, BPAT, CISO, CPLE, DUK, ERCO, FPC, FPL, ISNE, LGEE, MISO, NEVP, NYIS, PACE, PJM, PSCO, SOCO, SRP, SWPP, TVA (`results/phase3/fl_metrics_fedavg.json`). `BA_STATION_WBAN` in `noaa.py` has **no station for BPAT, CPLE, LGEE, NEVP, PSCO or SRP**. In that case `join_weather_to_load` silently substitutes `_seasonal_temp_proxy` (`allow_proxy_fallback=True`; `noaa_allow_proxy: true` in `configs/data/eia930_featured.yaml`). The dataset card lists a different BA set (PACW, LDWP, BANC, PSEI, SC, AECI…) and claims 100% LCD coverage. Check `data/processed/eia930_featured.parquet` or the build log to confirm.

**C6. Lags are row shifts on local-time data with gaps and DST. [Fact]**
`groupby("ba_id")[col].shift(lag)` (`safegrid/features/lags.py`) runs after `drop_duplicates` on local-time timestamps, with no reindexing to a complete hourly calendar (`safegrid/data/eia930_bulk.py`). Around DST changes and missing hours, `demand_lag_24` is not 24 hours. Temperature is in LCD local standard time while demand is in local prevailing time, so the join is off by one hour during daylight saving time **[Inference from `noaa.py` handling; confirm]**.

**C7. Headline metric dominated by a few BAs and by EIA-forecast anomalies. [Fact, from committed JSONs; see the CSV]**
- LightGBM beats the EIA forecast in **13 of 20** BAs. The median per-BA LightGBM/EIA MAE ratio is **0.854**, with a range of 0.20 to 1.24.
- The EIA forecast for **FPC** has a normalized MAE of **23.8%** of mean load, against 3–7% elsewhere. That suggests a data-quality problem in the published forecast.
- Dropping FPC, CISO and PJM cuts the aggregate improvement from **25.4% to 12.2%**.
- "Pooled MAE" in MWh is scale-dependent: the three largest error contributors account for 46% of the EIA forecast's total error.

**C8. DP results are not interpretable. [Fact]**
Pooled MAE is 6,208 at ε=8 and 4,312,116 at ε=1 (`results/phase4/dp_epsilon_frontier.json`), far above any BA's load. Client-level DP across 20 clients, with sample-weighted averaging and no output bounding, makes the accounting and the outcome questionable. **Drop DP from the paper.**

**C9. Deep-baseline numbers indicate bugs. [Fact]**
N-HiTS (2,228 MWh) and Chronos (20,216 MWh) are worse than seasonal naive (1,937 MWh) (`results/phase2/`). A reviewer will read this as an implementation error, not a finding. Fix both or remove them. Do not report them as "did not beat LightGBM".

**C10. "Economic value $1.51 B/yr" is not valid. [Fact]**
`safegrid/evaluation/economic.py` multiplies summed absolute error reduction by a $45/MWh price. Forecast-error cost is not |error| × wholesale price, since imbalance pricing, reserves and error netting all intervene. **Remove it from the abstract and paper.**

**C11. Significance testing is on stacked series. [Fact]**
The DM-HLN test and bootstrap run on all BA-hours concatenated (`baseline_comparison.json`), giving p≈0 from about 157k rows with cross-BA dependence. The inference unit should be the BA, with per-BA block bootstrap or DM tests and BH correction across BAs.

### 2.3 Major / minor issues

- **M1.** Pooled models fail badly on a few BAs: centralized MLP SWPP nMAE 18.5% and SRP 9.4%, FedAvg SWPP 13.8% (see the CSV). Investigate data anomalies or normalization before calling it "heterogeneity".
- **M2.** Compression: a single seed with no validation selection, and "none" (911) differs from the FedAvg 5-seed mean (809). Top-k 0.1 is *more* accurate than no compression, which points to seed noise. Move to the appendix with 5 seeds, or drop.
- **M3.** The privacy framing ("without sharing raw load series") does not hold, because EIA-930 BA demand is public. Present it as a simulation stand-in for data that is private in practice.
- **M4.** Thin data window: train covers 2022-01 to 2023-06 (one full summer), validation is 2023 H2 only, and the test (2024) has been reused across many iterations.
- **M5.** Repo hygiene: 264 files show as modified only because of CRLF/LF line endings (`git diff --ignore-cr-at-eol` is empty). `safegrid/federated/compression_runner.py` uses CR-only line endings. Add `.gitattributes`.
- **M6.** Tests could not be run in the review environment (no torch or lightgbm). Run `pytest` in the Windows venv and record the result.

### 2.4 What the current numbers do and do not support

From `SAFE-GRID EIA-930 per-BA analysis.csv`. All numbers are subject to C1–C6, so nothing here is publishable yet.

| Model | Median per-BA nMAE (% of mean load) |
|---|---|
| LightGBM | 3.09 |
| Ditto (5 seeds) | 3.15 |
| Local MLP (5 seeds) | 3.24 |
| EIA day-ahead | 3.49 |
| Centralized MLP (seed 0) | 3.50 |
| FedAvg (seed 0) | 3.52 |
| Same hour yesterday | 5.24 |
| Seasonal naive 168h | 9.69 |

- Ditto vs Local: median ratio 0.98; Ditto is worse in 5 of 20 BAs (3 by more than 2%). Under C3 and C4 this is not evidence that FL helps.
- Local MLP vs LightGBM: median ratio 1.00, essentially a tie.
- FedAvg and the centralized MLP do not beat local training for most BAs: 6 of 20 and 4 of 20 BAs respectively.

---

## 3. Paper A — what is needed

1. **[AUTHOR]** Locate the daily replication code (`legacy/v1_code/publication/`) and run bundle (`outputs/publication/daily-replication-v1/`). The verification report describes them in "the SAFE-GRID research checkout", possibly under `C:\Users\manoj\Desktop\Freevidya\` or elsewhere. Commit them to this repo, or a separate repo, before any work.
2. If they cannot be found, **do not submit manuscript 01**: its numbers would have no artifact, the same problem that sank v5.
3. If they are found, follow `SAFE-GRID Dev and Experiment Plan v2.md` unchanged.

---

## 4. Paper B — development and experiment plan (for the dev agent)

### 4.0 Rules

- The current `results/` are **development results**. The 2024 test is now treated as a development period. A new sealed holdout is required (D9).
- Every configuration, selection rule, primary comparison and pass/fail criterion goes into `configs/prereg_b.yaml`. Record its hash in the run manifest before the holdout is scored.
- No test-split access in any tuning script. Enforce this with a test.
- Numbers in the paper come only from output files; add a `check_numbers` script as in Plan v2.
- Out of scope for this paper: DP, economic value, "privacy-preserving" claims.

### 4.1 Code fixes (do first; each with tests)

| ID | Fix | Files | Acceptance test |
|---|---|---|---|
| D1 | Line-ending normalization (`.gitattributes`, `* text=auto eol=lf`); convert `compression_runner.py` | repo root | `git status` clean after renormalize |
| D2 | Hourly calendar per BA on a **UTC** index: reindex, flag missing hours, then compute lags by timestamp offset (not row shift). Define the forecast day in BA local time from the UTC index. | `safegrid/data/eia930_bulk.py`, `safegrid/features/lags.py`, `builder.py` | Test: `demand_lag_24(t) == demand(t − 24h)` across a DST change and a gap |
| D3 | Weather: add stations for BPAT, CPLE, LGEE, NEVP, PSCO and SRP **[AUTHOR/agent: choose representative airports and document them]**. Set `allow_proxy_fallback=False`; fail the build if any BA lacks real data; write per-BA source and coverage to the meta JSON. Align LCD LST to UTC. Gap filling must use past values only (forward fill ≤ 3 h) or leave NaN. | `safegrid/data/noaa.py`, `configs/data/*.yaml`, dataset card | Build fails on an unmapped BA; meta lists 20 real stations |
| D4 | Feature tiers in `forecast_task.yaml`: **T0** calendar + lags ≥ 24h only; **T1** = T0 + archived NWP temperature forecasts issued before the cutoff (only if a usable archive is found **[Not verified which]**); **T-oracle** = T0 + realized temperature, labelled as an upper bound. `temp_f`, `hdh` and `cdh` are banned in T0 and T1. | `configs/forecast_task.yaml`, `safegrid/config/forecast_task.py` | `test_forecast_task.py` asserts the bans per tier |
| D5 | EIA forecast handling: by default it is **not an input**, only a comparator. A separate "EIA-informed" variant may use it if its availability at the cutoff is documented; otherwise label it as using information that may arrive after the cutoff. Base the residual MLP on seasonal naive or lag-24 by default. | `safegrid/federated/partitions.py`, `fed_residual_mlp.py`, configs | Test: T0/T1 feature lists contain no `demand_forecast` |
| D6 | Cutoff and publication lag: make the origin explicit (e.g., 18:00 local on D) and a configurable demand publication lag (default conservative, e.g., 24h, plus a sensitivity run). Lags must use only data at or before (origin − lag). With a 24h lag, `demand_lag_24` is not available for late hours of D+1, so derive lags from the origin. | features + config | Test: no feature timestamp after origin − lag |
| D7 | Validation-only selection: rewrite `tune_fl_hparams.py` to use `split="val"`, remove the outcome-seeking `_score` gates, and select by mean per-BA validation nMAE. Add validation early stopping or round selection for local, centralized, FedAvg and Ditto. | `scripts/tune_fl_hparams.py`, `safegrid/federated/runner.py`, `loop.py` | Test: monkeypatch the test arrays to NaN and confirm tuning still runs |
| D8 | Matched budgets: local and centralized MLPs get the same maximum epoch exposure as FL (rounds × local epochs), with validation early stopping. Ditto's personal epochs count toward its budget. Report total gradient steps per arm. | `runner.py` | Budget table auto-generated |
| D9 | New sealed holdout: rebuild data through the latest available EIA-930 period. **[Not verified]** whether newer PUDL/Zenodo releases or the EIA bulk files cover 2025; the agent must check. Splits: train 2022-01 → 2024-06, validation 2024-07 → 2024-12, holdout 2025 (sealed). If 2025 is unavailable, use rolling-origin evaluation and state that the 2024 test was used during development. | data configs | Holdout hash sealed before scoring |
| D10 | Metrics and inference: primary per-BA nMAE and MASE (versus seasonal naive 168h), daily-peak MAE, and peak-hour timing error. Report the harm share (BAs worse than local). Bootstrap across BAs with a nested within-BA moving block (7 days). Run DM tests per BA with BH correction. Keep pooled MAE as secondary. | `safegrid/evaluation/metrics.py`, `stats.py`, `reports/tables.py` | Unit tests with known values |
| D11 | EIA forecast data-quality screen: flag BA-days where the EIA forecast error exceeds a fixed, pre-registered threshold (e.g., > 5× that BA's median daily error) or the forecast is missing or zero. Report comparisons with and without flagged data. Investigate FPC, SWPP and SRP explicitly. | new `safegrid/evaluation/df_quality.py` | Report lists flagged BA-days |
| D12 | Deep baselines: fix or remove N-HiTS and Chronos. If kept, they must beat seasonal naive on the validation set before inclusion (sanity gate). | `safegrid/models/nhits.py`, `chronos.py` | Sanity gate logged |
| D13 | Remove DP and economic value from the paper pipeline (`build_paper.py`, the `PAPER_DRAFT` generator); keep the code but exclude its outputs | `scripts/build_paper.py`, `export_results_for_review.py` | Paper bundle has no DP or USD numbers |

### 4.2 Experiments (run after D1–D13; development runs on validation only)

**E1 — Main benchmark (essential).** 20 BAs, tiers T0 and T-oracle (and T1 if available), 5 seeds for neural arms. Arms:

- seasonal naive 168h;
- same hour yesterday (origin-respecting);
- EIA day-ahead (comparator);
- local LightGBM;
- pooled LightGBM with a BA indicator;
- local MLP;
- centralized MLP;
- FedAvg;
- FedProx;
- Ditto;
- Local + Ditto average.

**E2 — Cold-start (essential if the paper claims "when FL helps").** Leave one BA out, so each of the 20 BAs is a target in turn:

- **Donors:** the other 19 BAs, trained up to the onboarding date.
- **Target history:** k ∈ {30, 90, 365} days before the onboarding date.
- **Onboarding dates:** the first of each quarter in the holdout year; score the next 56 days without refitting.
- **Arms:** local LightGBM, local MLP, pooled-donor MLP (zero-shot and fine-tuned), FedAvg on donors (zero-shot and fine-tuned), Ditto-style proximal fine-tuning (frozen federation), and Ditto with the target joining for R rounds.
- **Hyperparameters:** chosen by leave-one-donor-out simulation on validation only.

**E3 — Communication (strengthening).** Report bytes for donor pretraining, the incremental cost of onboarding one BA, and per-round costs for the best arm. Run compression only if E1 shows FL is competitive: 5 seeds, validation-selected.

**Smallest first run (gate):** E1 at tier T0 on validation (2024 H2), one seed, with arms seasonal naive, local LightGBM, local MLP, centralized MLP, FedAvg and Ditto.

- **Continue to the full matrix** if Ditto or FedAvg reach a median per-BA validation nMAE within 3% of the best local model.
- **For E2**, the pooled-donor fine-tuned arm must beat local LightGBM at k=30 by at least 5% median in at least 12 of 20 BAs.
- **If neither holds,** the paper becomes a well-controlled negative result (§4.4).

### 4.3 Pre-registered criteria (write in `prereg_b.yaml` before opening the holdout)

- **H1 (personalized FL vs local, full history):** Ditto/Local median per-BA nMAE ratio ≤ 0.98 with BA-bootstrap upper CI < 1.00, and harm share ≤ 4 of 20.
- **H2 (cold start, k=30 and k=90):** FedAvg-fine-tuned/Local-LightGBM median ratio ≤ 0.95 with upper CI < 1.00, and harm share ≤ 4 of 20.
- **H3 (federation cost):** FedAvg-fine-tuned vs pooled-donor-fine-tuned median ratio ≤ 1.03, upper CI < 1.05.
- **H4 (operator comparison, descriptive):** report per-BA ratios against the EIA forecast for T0 and T-oracle, with and without D11 flags. No headline percentage unless it holds after screening.
- **Multiplicity:** Holm correction across H1, H2@30, H2@90 and H3.

### 4.4 What the paper can claim, by outcome

- **FL wins (H1 or H2 pass):** "Under a forecast-time-valid protocol across 20 US BAs, personalized FL / federated transfer reduced day-ahead error by X% (median) for BAs with ≤ 90 days of history; Y of 20 BAs were harmed. Onboarding cost was Z MB." Caveats: simulated federation on public data, one holdout year, no privacy guarantee.
- **Helps some BAs:** a descriptive analysis of which BAs benefit, by history length, size, volatility and similarity to donors. With n=20 this is not causal. The local+FL average becomes the practical recommendation if it limits harm.
- **FL loses:** "With forecast-time-valid inputs, local gradient boosting matched or beat federated MLPs; FedAvg harmed most BAs." This is a publishable negative result. The contributions become the protocol, the leakage audit (oracle weather and EIA-forecast inputs) and the operator comparison.

### 4.5 Manuscript changes (Paper B)

- **Title:** remove "Honest Privacy–Utility Tradeoffs", since DP is dropped. For example: "When Does Federated Learning Help Day-Ahead Load Forecasting? A Forecast-Time-Valid Benchmark across 20 U.S. Balancing Authorities".
- **Abstract:** remove the $1.51 B, DP and "matches centralized without sharing raw data" claims. Report per-BA medians and harm shares.
- **Add sections:** a leakage audit section showing how results move from T-oracle to T0. This is a contribution in itself. Add a threats-to-validity section.
- **Related work:** Sarker et al. 2024, FL for load forecasting including personalized and cold-start FL, local vs global models, time-series foundation models, and BuildingsBench. Verify every reference against its DOI.
- **Venue [AUTHOR]:** the repo targets IEEE TSG (`docs/PHASE0_VENUE_SCAN.md`); I have not verified its current scope. Confirm on the journal site.

### 4.6 Order and gates

1. D1, then D2–D6 (data rebuild), then D7, D8, D10, D11 and D13. Run `pytest` in the Windows venv; all tests must pass.
2. The smallest first run on validation. **[AUTHOR]** reviews whether to expand.
3. Fix or drop deep baselines (D12). Write `prereg_b.yaml`. **[AUTHOR]** approves it.
4. Full E1 and E2 on validation for selection, then a single scoring pass on the holdout.
5. Rewrite the manuscript (4.5), run `check_numbers`, verify references, archive with a DOI, run the venue check.

### 4.7 Definition of done (Paper B)

- [ ] No realized weather or EIA-forecast input in the primary tier; tests enforce it.
- [ ] All 20 BAs have documented real weather sources, or weather is excluded.
- [ ] No tuning script touches holdout data; prereg hash precedes holdout scoring.
- [ ] Matched training budgets reported.
- [ ] Per-BA metrics, harm share and BA-level intervals in the main tables.
- [ ] No DP, USD-value or privacy claims.
- [ ] Deep baselines pass the sanity gate or are removed.
- [ ] Numbers verified against outputs; references verified; code archived with a DOI.

---

## 5. Decisions needed from the author

1. Which paper to prioritize: B (recommended), or A first if its code is found quickly.
2. Where the daily replication code and bundle are (needed for A).
3. Where `data/processed/` and `outputs/` live. The results reference `C:\Users\manoj\Desktop\Freevidya\SAFE-GRID\outputs\…`. Folder access was declined in this session; the agent working locally will need them.
4. Weather stations for the six unmapped BAs, and whether to look for an archived NWP forecast source.
5. Venue choice and any employer publication or IP review.
