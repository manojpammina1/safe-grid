# SAFE-GRID — Development and Experiment Plan to Reach a Submittable Manuscript (v2)

Audience: the dev/research agent doing the work, and the author (Manoj) for the decisions marked **[AUTHOR]**.
Companion document: `SAFE-GRID Resubmission Review and Revision Plan.md` (concern IDs M1–M6, m1–m10 refer to it).
Goal: a reproducible re-evaluation paper on the **three-dataset daily benchmark** (Victoria, Panama, Household), ready to submit to a journal whose scope the author has confirmed.

---

## 0. Ground rules (apply to every task)

1. **No invented numbers.** Every number in the manuscript must be produced by code in the repository and appear in a machine-readable output file. No hand-typed or rounded-by-hand values.
2. **The v1 run is frozen.** `outputs/publication/daily-replication-v1/` is read-only. All new work goes to `outputs/publication/daily-replication-v2/`.
3. **No original (pre-replication) scores as results.** They may appear only in a provenance note, labelled as untraceable.
4. **Scope lock.** No EIA-930, hourly, cold-start, Ditto or privacy experiments. Those belong to a separate future paper.
5. **Pre-register before scoring test data.** Each new experiment's configuration, selection rule and primary comparisons go into `prereg_v2.yaml`; its SHA-256 is recorded in the manifest **before** any test-period prediction is scored.
6. **Same protocol as v1.** Same splits (floor(0.70n), floor(0.85n)), same 48-day window, same input channels, same train-only scaling, same seeds (42, 123, 202, 777, 2026), same paired moving-block bootstrap (5,000 samples, blocks of 7, sensitivity 14).
7. **Author-only facts.** Anything about data lineage, permissions, Sarker et al.'s exact datasets, funding, authorship or employer approval is written as `[AUTHOR TO CONFIRM: …]`, never filled in by the agent.
8. **Change log.** Maintain `CHANGELOG_v2.md`: each entry = task ID, files changed, concern ID addressed, output files produced.

---

## 1. Setup (Task S)

| ID | Task | Acceptance |
|---|---|---|
| S1 | Locate the research checkout (contains `legacy/v1_code/publication/`, `outputs/publication/daily-replication-v1/`). It is **not** in `C:\niw\safe-grid` (that folder holds only manuscript files). **[AUTHOR]** connect or point the agent to it. | Agent can list both paths. |
| S2 | Create a git branch `v2-resubmission`. Tag current state `v1-frozen`. | Tag exists. |
| S3 | Recreate the environment from the v1 manifest (Python 3.11.9, PyTorch 2.6.0+cu124, LightGBM 4.6.0, statsmodels 0.14.6, SHAP 0.51.0). | `pip freeze` diff vs manifest is empty or documented. |
| S4 | **Regression check:** rerun `evaluate.py` on the v1 bundle; confirm all 167 group metrics reproduce exactly. Run the existing 17 tests. | All tests pass; metrics diff = 0. Record in `CHANGELOG_v2.md`. |
| S5 | Create `outputs/publication/daily-replication-v2/` and `legacy/v1_code/publication/v2/` for new scripts. New scripts must import the v1 data loading, windowing, splitting and scoring functions rather than re-implementing them. | Code review: no duplicated split/scale logic. |

---

## 2. Workstream A — Analyses from existing predictions (no training)

These use only `predictions.csv.gz` and `forecast_index.csv` from v1. Do them first; they are cheap and may change the narrative.

### A1. Complete per-client comparison table (addresses M6)

- Compute per-client MAE, RMSE, R², seasonal MASE and macro MASE for **all** models, including LightGBM, ARIMA, persistence, weekly naive, local/pooled GRU and all FedAvg arms.
- Paired block-bootstrap intervals for: best FedAvg arm − LightGBM (macro), pooled GRU − LightGBM (macro).
- Output: `v2/tables/table_all_models_per_client.csv`, `v2/tables/paired_intervals_A1.csv`.
- Acceptance: values for rows already in the verification report match exactly.

### A2. COVID-19 period split (addresses M4)

- Fixed cut date: **2020-03-01** (pre-registered; do not tune). Segments: test dates < cut, ≥ cut. Household (2010) is unaffected; report it as a single segment.
- Per client × segment × model: n dates, MAE, seasonal MASE (same training-period scale as v1).
- Paired intervals within segment for the four headline comparisons: hybrid vs weekly naive; hybrid vs LightGBM; FedAvg vs local GRU; FedAvg vs pooled GRU.
- Rank-stability summary: Spearman correlation of model rankings between segments per client.
- Output: `v2/tables/covid_split.csv`, `v2/figures/covid_split.pdf`.
- Text rule: if any headline sign flips between segments, the abstract must say so. If not, one sentence in Results plus the appendix table.

### A3. Per-date error diagnostics (supports threats-to-validity section)

- Plot daily absolute error over the test period for LightGBM, hybrid, pooled GRU, dense FedAvg per client.
- Flag the 10 largest errors per client with dates (holidays, lockdown dates). No narrative claims beyond what the plot shows.
- Output: `v2/figures/error_timeline_{client}.pdf`.

### A4. Multiple-comparison note

- Apply Holm correction to the set of pre-specified paired comparisons (v1 table + A1 + new experiments' primary comparisons). Report both unadjusted and Holm-adjusted conclusions.
- Output: `v2/tables/holm_summary.csv`.

---

## 3. Workstream B — New experiments (small, pre-registered)

Write `prereg_v2.yaml` with all of B1–B4 **before** running any of them. Hash it into `v2/manifest.json`.

### B1. FedAvg training-budget control — **essential** (addresses M3)

**Question:** Is FedAvg's deficit vs local and pooled GRU caused by the 12-round × 2-epoch budget?

| Arm | Rounds R | Local epochs E | Exposure cap | Notes |
|---|---|---|---|---|
| FedAvg-v1 (existing) | 12 | 2 | 24 | reuse v1 outputs |
| FedAvg-R24E1 | 24 | 1 | 24 | same cap, more communication |
| FedAvg-R48E1 | 48 | 1 | 48 | cap relaxed |
| FedAvg-R48E2 | 48 | 2 | 96 | cap relaxed further |
| Local GRU-96, Pooled GRU-96 | — | 96 epochs | 96 | matched controls for the relaxed cap, validation-selected epoch |
| FedProx-R24E1 (optional) | 24 | 1 | 24 | μ ∈ {0.001, 0.01, 0.1} chosen on validation |

- Everything else as v1: same GRU builder, batch 128, Adam 1e-3, fresh optimizer per round, weighting by training-window count, checkpoint selection by mean client validation seasonal MASE (shared) / native validation MAE (local).
- Five seeds each.
- **Primary FedAvg arm rule (pre-registered):** the FedAvg variant with the lowest *validation* macro MASE is the primary arm. All variants are reported.
- Primary comparisons: primary FedAvg − local GRU (matched cap); primary FedAvg − pooled GRU (matched cap). Macro MASE, paired intervals.
- Also log serialized bytes per variant (dense encoding).
- Outputs: `v2/runs/B1/…`, `v2/tables/fedavg_budget.csv`, `v2/figures/fedavg_val_curves.pdf` (validation macro MASE by round, per variant).
- **Text rules:**
  - If primary FedAvg interval vs local GRU still lies entirely above 0 → keep "FedAvg underperforms local training" and add "robust to the training budgets tested".
  - If the interval includes 0 → rewrite to "FedAvg matched local training only with R rounds / B MiB; it did not match pooled training" (or whichever holds).
  - If FedAvg beats local → report it; the conclusion changes accordingly. Do not suppress.

### B2. PSO versus random search at equal budget — strengthening (addresses m2)

- Budget: 20 candidate evaluations (= 5 particles × 4 iterations), 12 epochs each, same search space, same objective (min validation MAE).
- Search seeds: 3 per method (PSO seeds 42, 43, 44; random-search seeds 42, 43, 44). Each selected configuration retrained with the 5 final seeds for 24 epochs.
- Primary comparison: mean test MAE across search seeds — PSO vs random search vs fixed hybrid; paired intervals on per-target losses averaged over all runs.
- Outputs: `v2/tables/pso_vs_random.csv`, search traces as JSON.
- Text rule: if PSO ≈ random search, state "PSO offered no advantage over random search at this budget." If skipped, the manuscript must say "at this search budget" everywhere PSO is discussed.

### B3. Pooled LightGBM — strengthening (addresses M6)

- One LightGBM fitted on the union of the three clients' training windows using each client's own train-only min–max scaling, plus a client indicator feature; leaves ∈ {7, 15, 31} chosen on mean client validation seasonal MASE.
- Predictions restored to native units; scored on identical test dates.
- Output: row added to `table_all_models_per_client.csv`.
- Purpose: separates "sharing helps" from "neural sharing helps".

### B4. Victoria temperature sensitivity — optional (addresses m1)

- **Only if** the Victoria archive contains temperature columns (check first; record column names in the changelog).
- Add max/min temperature for the target day as inputs to LightGBM and the fixed hybrid. Label clearly as **realized-weather oracle** (not available at forecast time).
- Output: appendix table. Text: "with realized temperature, rankings did/did not change". No operational claim.

### Run budget estimate (hardware from v1: RTX 2080 SUPER)

These are estimates; record actual wall-clock in the manifest.
- B1: ≈ 6 arms × 5 seeds of a small GRU — short (v1 trained 167 groups on the same machine).
- B2: 2 methods × 3 search seeds × 20 candidates × 12 epochs + 6 × 5 final retrains.
- B3, B4: minutes.

### Tests to add (`legacy/v1_code/publication/v2/test_v2.py`)

1. Every new arm's prediction file uses exactly the v1 `forecast_index.csv` target dates per client.
2. No test-period date appears in any selection input (perturb test targets → selections unchanged; reuse the v1 test pattern).
3. `prereg_v2.yaml` hash in manifest was written before the first test-scoring timestamp.
4. Byte counting for new FedAvg variants matches encode/decode round-trip.
5. Regression: v1 metrics unchanged after v2 code changes.

Acceptance for Workstream B: all tests pass; independent recomputation of MAE/RMSE/R² from prediction files with scikit-learn matches the reported tables (as done in v1).

---

## 4. Workstream C — Manuscript rewrite

Start only after A and B outputs are final. Write in the clean manuscript; produce a tracked-changes version too.

### C1. New title and framing (M1)

Options (author picks):
- "Do Attention Hybrids, Particle Swarm Tuning and Federated Averaging Improve Daily Load Forecasting? A Reproducible Three-Dataset Re-evaluation"
- "Re-evaluating an Attention-GRU, PSO and Federated Learning Pipeline for Daily Electricity Load Forecasting under a Leakage-Controlled Protocol"

Remove from title/keywords: "framework", "data engineering", "explainable".
Keywords: load forecasting; reproducibility; federated averaging; forecast evaluation; benchmark.

### C2. Target structure and lengths (indicative; adjust to venue)

| Section | Content | ≈ words |
|---|---|---|
| Abstract | Negative findings in first 3 sentences; numbers from v2 tables only | 200–250 |
| 1 Introduction | Problem: published hybrid+PSO+FL pipelines report gains without strong baselines or traceable runs. Contribution list (max 3): (i) leakage-controlled reproducible protocol and released bundle; (ii) evidence that attention, PSO and FedAvg do not beat simple/strong baselines here; (iii) accuracy–payload trade-off of sparse updates. 3 research questions. | 700 |
| 2 Related work | 2.1 Hybrid deep models for STLF and the Sarker et al. design; 2.2 FL and personalised FL for load forecasting; 2.3 local vs global models; 2.4 forecast evaluation and reproducibility practice | 1,000 |
| 3 Re-evaluated design and protocol | Table: Sarker et al. design vs this study (components, datasets, forecast origin, splits, scaling, baselines, selection, reported metrics) with page refs **[AUTHOR TO CONFIRM from full text]**; leakage fixes vs original notebook (global imputation; PSO validation overlapping test) | 1,000 |
| 4 Experimental setup | Data (Table 1), models, FL arms incl. B1, PSO incl. B2, metrics, bootstrap, Holm | 900 |
| 5 Results | 5.1 Victoria architectures; 5.2 all models per client (A1, B3); 5.3 training regimes incl. budget control (B1); 5.4 payload; 5.5 robustness: COVID split (A2), block length, Holm (A4) | 1,300 |
| 6 Discussion | Why strong baselines win here; what the FL result does and does not imply (3 dissimilar clients); implications for reporting | 600 |
| 7 Threats to validity | three clients; one test period each; single household, possible partial days; no weather (B4 if run); COVID overlap; yesterday's demand assumed available; small PSO budget; unadjusted vs Holm | 400 |
| 8 Conclusion | Only claims supported by intervals | 200 |
| Appendix | SHAP (shortened, m4); PSO traces; hardware/software; provenance note on untraceable original scores | — |

### C3. Tables and figures (final set)

1. Table 1 Data and splits (exists).
2. Table 2 Design comparison with Sarker et al. (new).
3. Table 3 Victoria all models (exists, add B2 rows).
4. Table 4 All models per client + macro MASE (A1, B3).
5. Table 5 GRU training regimes incl. B1 variants, with MiB.
6. Table 6 COVID split summary (A2).
7. Figure 1 Workflow (update labels to match new framing).
8. Figure 2 Paired differences forest plot (all pre-specified comparisons, Holm flags).
9. Figure 3 Accuracy vs payload.
10. Appendix figures: SHAP, error timelines, FedAvg validation curves.

### C4. Fix list from review

- m6 reduce RQs to three; m7 add threats section; m8 rebuild equations (4), (6)–(8) as native Word equations and check rendering; m3 justify or harmonise checkpoint selection; m5 state payload is an encoding property, not an operational bottleneck.
- Search-and-check: no sentence claims a gain where the paired interval includes zero.
- Consistency script: `v2/tools/check_numbers.py` extracts every number from the .docx and confirms it exists in a v2 output CSV (tolerance: displayed rounding). Output a report; zero unmatched numbers required.

### C5. Literature (m9)

- Target ≥ 25 references, alphabetised, in the venue's style.
- Required areas: hybrid CNN/attention/GRU STLF; FL for load forecasting (incl. asynchronous and personalised variants); FL personalisation methods; local vs global forecasting (Montero-Manso & Hyndman, 2021, IJF 37(4):1632–1653); forecast evaluation (Tashman 2000; Hyndman & Koehler 2006); large benchmark evidence where tree models perform strongly; reproducibility in ML.
- **Verification rule:** every reference must have a DOI or stable URL that the agent has opened and matched (authors, year, title, venue). Produce `v2/references_verification.csv` with columns: key, DOI/URL, checked_on, matched (Y/N). No unverified references in the manuscript.

---

## 5. Workstream D — Reproducibility package (m10)

| ID | Task | Acceptance |
|---|---|---|
| D1 | `README_reproduce.md`: exact commands for v1 and v2, expected runtime, hardware, CPU-vs-GPU caveat. | A clean machine run reproduces Table 4 from predictions in one command. |
| D2 | Data licence check per dataset (Kaggle Victoria, Mendeley Panama, UCI Household). Decide: redistribute aligned files, or provide download + hash-verification script. **[AUTHOR]** approves. | Licence table in README. |
| D3 | Archive: code, configs, prereg, manifests, predictions, metrics, checkpoints (if size allows) to a DOI-issuing repository (e.g., Zenodo). **[AUTHOR]** owns the account and release. | DOI inserted in Data and Code Availability. |
| D4 | Software licence file (author choice, e.g., MIT). **[AUTHOR]** | LICENSE present. |

---

## 6. Workstream E — Venue and submission package

### E1. Venue selection **[AUTHOR decides; agent prepares]**

Candidates found by search; **their scope, APCs and article types were not verified** — the agent must read each journal's own "Aims and scope" and "Guide for authors" page and record findings in `v2/venue_check.md` before formatting:

| Candidate | Why it may fit | Check |
|---|---|---|
| Intelligent Systems with Applications (Elsevier) | Venue of Sarker et al. 2024; a direct re-evaluation is naturally relevant to its readers | Scope, whether re-evaluation/replication articles are accepted, APC (listed in DOAJ → likely open access with fee) |
| Energy and AI (Elsevier) | AI methods for energy systems | Scope, novelty expectations, APC |
| Energy Informatics (Springer Open) | Data/ML for energy systems | Scope, article types, APC |
| Sustainable Energy, Grids and Networks (Elsevier) | Grid-side forecasting | Scope fit for ML benchmark papers |

Recommendation (interpretation, not verified fact): ISWA first, because the paper directly re-evaluates a design published there; prepare a cover letter that frames it that way. Avoid method-novelty venues (e.g., TNNLS) for this version.

### E2. Submission package

- Cover letter: contribution as reproducible re-evaluation; one paragraph on relation to Sarker et al.; disclose prior TKDE desk rejection only if the venue asks.
- Highlights (if required), graphical abstract (if required).
- Declarations: CRediT roles, funding, competing interests, data availability, generative-AI use statement (many publishers now require one). All **[AUTHOR TO CONFIRM]**.
- **[AUTHOR]** Check whether an employer publication / IP / compliance review applies before external submission.
- Suggested reviewers (if requested): author supplies; agent must not invent names.

---

## 7. Order of work and gates

| Step | Tasks | Gate to proceed |
|---|---|---|
| 1 | S1–S5 | v1 metrics reproduce exactly |
| 2 | A1–A4 | Tables generated; author reviews whether COVID split changes the story |
| 3 | Write `prereg_v2.yaml`; hash it | Author approves prereg |
| 4 | B1 (+B3); then B2; B4 if data allow | All v2 tests pass; independent metric recomputation matches |
| 5 | C1–C5 | `check_numbers.py` reports 0 unmatched numbers; reference verification 100% |
| 6 | D1–D4 | DOI issued |
| 7 | E1–E2 | Author sign-off on venue, declarations, final PDF in venue template |

Indicative effort (estimate, not commitment): steps 1–2 ≈ 2–3 days; step 4 ≈ 3–5 days including runs; step 5 ≈ 5–7 days; steps 6–7 ≈ 2–3 days plus author turnaround.

---

## 8. Definition of done ("submittable")

- [ ] All numbers trace to v1/v2 output files (`check_numbers.py` = 0 unmatched).
- [ ] B1 completed and the FedAvg conclusion follows the pre-registered text rule.
- [ ] A1, A2 tables in the manuscript; COVID effect stated.
- [ ] Sarker et al. comparison table with page references confirmed by the author.
- [ ] Threats-to-validity section present.
- [ ] Title/abstract contain no "framework", "explainable" or novelty claims unsupported by intervals.
- [ ] ≥ 25 verified references; verification CSV complete.
- [ ] Public archive with DOI; licence table.
- [ ] Venue scope verified from the journal's own pages; template and declarations complete.
- [ ] Author has closed AQ1–AQ4 in `04 SAFE-GRID Outstanding Author Queries.docx`.

## 9. What the agent must not do

- Tune models on test data, change split dates, or drop clients/dates to improve results.
- Add new architectures to make the hybrid win.
- Claim privacy, deployment readiness, latency, cold-start benefit, or generalisation beyond three series.
- Fill author-only fields, invent references, reviewers, approvals or data permissions.
