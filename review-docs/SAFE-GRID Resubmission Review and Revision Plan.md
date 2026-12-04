# SAFE-GRID — Pre-submission Peer Review and Revision Plan

Manuscript reviewed: `01 SAFE-GRID Revised Clean Manuscript.docx` (≈3,800 words), with `SAFE-GRID Experimental Verification Report.md` and `04 SAFE-GRID Outstanding Author Queries.docx`.
Context: desk-rejected by IEEE TKDE (out of scope; "application-level integration of existing techniques").
Reviewer stance: skeptical reviewer for an applied energy-forecasting / applied-ML journal.

Scope rule for everyone using this plan: this paper is the **three-dataset daily benchmark only**. The hourly EIA-930 cold-start study is a separate future paper. No EIA-930 results exist yet; do not mention them as evidence.

---

## Part 1 — Review

### Recommendation

**Major revision. Not publish-ready.** The experimental work is careful and reproducible, which is uncommon and valuable. But the paper is framed as a new "framework" while its own results show the framework's components do not help. That mismatch is what reviewers will reject. Reframed as a reproducible re-evaluation, with a few cheap controls added, it can be publishable in an applied forecasting or energy-AI journal.

### Summary of the evidence (from the verification report — existing evidence)

- Victoria: fixed CNN-Attention-GRU MAE 8,217 MWh vs weekly naive 9,693 vs LightGBM 6,287.
- Attention ablation: 68 MWh difference, 95% interval −296 to 402 (no evidence of a gain).
- PSO-selected model is worse than the fixed model by 406 MWh (94 to 760).
- Macro seasonal MASE: pooled GRU 0.819, LightGBM 0.800, ARIMA 0.821, local GRU 0.935, dense FedAvg 1.037, top-k FedAvg 1.059.
- Top-k sparse updates cut two-way payload by 40% (1.83 → 1.10 MiB total) at higher error.

### Major concerns

**M1. Framing contradicts the results.** The title ("Federated Explainable Data Engineering Framework … Integrating …"), abstract and objectives present an integrated framework. But the centralized hybrid and the federated GRU are separate experiments, SHAP covers only one Victoria checkpoint, and every component (attention, PSO, FL, compression) fails to beat a simpler alternative. A reviewer will say the paper proposes nothing that works. The defensible contribution is: *under a leakage-controlled, reproducible protocol, a published-style CNN-Attention-GRU + PSO + FL + sparsification pipeline does not outperform strong simple baselines on these datasets.*

**M2. Positioning against Sarker et al. (2024) is missing.** Sarker et al. combined the same components and (per the authors) used the same three datasets. The manuscript mentions them in one sentence in §2.2. The paper must state plainly that it re-evaluates this design, list the protocol differences (forecast origin, splits, scaling, leakage fixes, baselines), and say whether the reported numbers are comparable. Without this, reviewers will treat it as a weaker duplicate.

**M3. The FedAvg result may be a training-budget artefact.** FedAvg used 12 rounds × 2 local epochs under a matched exposure cap. Pooled training beats local (0.819 vs 0.935), so a shared model can help here, yet FedAvg trails pooled by 0.22. A reviewer will ask whether FedAvg was undertrained or suffered client drift. A control with more rounds and fewer local epochs (same or relaxed exposure) is needed before claiming FedAvg underperforms.

**M4. Test periods overlap COVID-19.** Victoria tests run 2019-12-03 to 2020-10-06; Panama 2019-09-09 to 2020-06-27. Both include 2020 lockdowns, a large demand shift. Reviewers will ask how much of the ranking is driven by the shift. Report metrics before and after 2020-03-01 per client (can be computed from existing predictions, no retraining).

**M5. Federation premise is weak.** The three "clients" are a state grid (MWh), a national grid (MW) and one French household (kWh), from different years. No real organisation would federate these. Present the setup honestly as a heterogeneity stress test, not as a deployment scenario, and say that conclusions about FL are limited to three highly dissimilar clients.

**M6. Strongest baselines are not in the federated comparison.** Table 5 compares GRU regimes only. LightGBM (macro 0.800) and ARIMA (0.821) match or beat the pooled GRU but are absent from Table 5. Add them, so readers see that the best federated arm is ~30% worse than a local tree model.

### Minor concerns

- m1. No weather inputs. Justified for cross-dataset consistency, but it handicaps all models for system-level load. If the Victoria archive contains temperature, a Victoria-only sensitivity run (clearly labelled as realized, not forecast, weather) would show whether rankings change.
- m2. PSO budget is tiny (5 particles × 4 iterations, 12 epochs, one seed). The claim must be limited to "at this budget"; ideally compare against random search with the same 20 evaluations.
- m3. Checkpoint selection differs by regime (shared models by mean client validation MASE; local by native-unit MAE). Justify or harmonise.
- m4. SHAP section adds little: additivity residuals (689 MWh at 2,048 samples) are large relative to the differences being explained, and the top features are calendar terms. Shorten and move to an appendix, and remove "Explainable" from the title.
- m5. Communication numbers are small (≈1–2.6 MiB total). State that the payload result is a property of the encoding, not an operational bottleneck.
- m6. Six research questions for a negative-result benchmark is too many. Reduce to three (architecture, training regime, communication).
- m7. §1.6 promises a limitations section that does not exist. Add "Threats to validity": three clients, one test period each, single household with possible partial days, no weather, COVID overlap, unadjusted multiple comparisons, assumption that yesterday's demand is available at forecast time.
- m8. Equations (4) and (6)–(8) appear garbled in text extraction (e.g., "WGlobal=k=1KnknWk"). Check rendering in Word and the target template.
- m9. References: only 14; list not alphabetised (Hyndman, Tashman at end); several are general surveys. Missing core literature on FL for load forecasting, personalised FL, local vs global forecasting models, and forecast-evaluation practice.
- m10. Data/code availability: the bundle is described but not public. A DOI-backed archive is expected for a reproducibility paper (see AQ3).

### What the paper can credibly claim after revision

- Under the stated protocol, LightGBM and ARIMA are the strongest or near-strongest models; the attention hybrid improves on weekly naive on Victoria but not on LightGBM.
- No evidence that attention or (small-budget) PSO improves accuracy.
- With three heterogeneous clients, FedAvg underperforms local and pooled training (subject to the M3 control); top-k sparsification saves 40% payload at measurable accuracy cost.
- Original manuscript scores could not be reproduced or traced; the paper reports a reproducible replacement (keep this transparent — it is a strength).

It must **not** claim: a new framework, privacy, operational readiness, cold-start benefit, or generalisation beyond these three series.

---

## Part 2 — Revision plan for the working agent

### Ground rules

1. Do not invent, edit or round numbers by hand. Every number must come from the run bundle (`outputs/publication/daily-replication-v1/`) or a new, logged run.
2. Do not use any original (pre-replication) scores as results.
3. Do not mention EIA-930 or cold-start results as evidence.
4. New experiments must use the existing protocol (`legacy/v1_code/publication/PROTOCOL.md`), seeds 42, 123, 202, 777, 2026, and the same splits; freeze configurations before scoring test data and record hashes in the manifest.
5. Keep a change log mapping each edit to the concern ID (M1–M6, m1–m10).

### Tier A — Essential before submission

| ID | Task | Type | Done when |
|---|---|---|---|
| A1 | Reframe title, abstract, introduction, objectives and conclusion as a reproducible re-evaluation (M1). Suggested title pattern: "Do attention hybrids, PSO and federated averaging improve daily load forecasting? A reproducible three-dataset re-evaluation". Remove "framework", "data engineering", "explainable" from the title. | Writing | Abstract states the negative findings in the first three sentences; contribution list has ≤3 items, all supported by tables. |
| A2 | Add a subsection positioning the paper against Sarker et al. 2024 (M2): what is the same, what protocol differences exist, why numbers differ. Authors must confirm the dataset overlap from the paper's full text. | Writing + author check | Side-by-side table of design choices; no claim about Sarker's numbers without page citation. |
| A3 | FedAvg budget control (M3): run at minimum (a) E=1, R=24 (same exposure cap) and (b) E=2, R=48 (cap relaxed), five seeds, validation-selected round. Optionally FedProx at (a). | New experiment (small) | New rows in Table 5 with paired intervals vs local and pooled GRU; text updated to whichever conclusion results. |
| A4 | COVID split analysis (M4): from existing `predictions.csv.gz`, compute per-client MAE/MASE for test dates before and after 2020-03-01 (Victoria, Panama; Household is 2010 so unaffected). | Analysis only | Appendix table; text notes whether rankings change. |
| A5 | Add LightGBM, ARIMA, persistence and weekly naive to Table 5 per-client and macro MASE (M6). | Analysis only | Table 5 includes these rows. |
| A6 | Add "Threats to validity" section (m7) and rewrite federation premise as a heterogeneity stress test (M5). | Writing | Section lists every item in m7. |
| A7 | Expand literature review (m9): FL load forecasting incl. personalised FL; local vs global models (Montero-Manso & Hyndman, 2021, IJF); forecast-evaluation practice; benchmark studies where tree models dominate. Verify every reference exists and is cited correctly; no reference added without DOI or stable URL. | Writing + verification | ≥25 verified references; alphabetised; journal style applied. |
| A8 | Fix equation rendering (m8) and reduce research questions to three (m6). | Editing | Equations render in the target template. |
| A9 | Public archive (m10, AQ3): deposit code, hashes, predictions, checkpoints (subject to data-licence check) with a DOI; update the availability statement. | Author action | DOI in manuscript. |
| A10 | Close AQ1 and AQ2 in the author-queries document (data lineage, approval of new results). | Author action | Both marked closed with evidence. |
| A11 | Choose target venue and confirm scope on the journal's own website before formatting; then apply template and declarations. Candidates to check (not verified): applied energy-forecasting / energy-AI journals, or *Intelligent Systems with Applications* (Sarker's venue, which may suit a re-evaluation). | Author decision | Venue chosen; cover letter explains the re-evaluation contribution. |

### Tier B — Strengthening (do if time allows)

| ID | Task | Done when |
|---|---|---|
| B1 | PSO vs random search at equal budget (20 evaluations, same epochs) (m2). Otherwise reword PSO claim to "at this search budget". | Paired interval reported, or claim qualified. |
| B2 | Pooled LightGBM across the three clients (scaled targets) as a non-neural shared-model baseline. | Row added to Table 5. |
| B3 | Victoria temperature sensitivity, only if the archive has temperature columns; label as realized-weather (oracle) input (m1). | Appendix table. |
| B4 | Harmonise checkpoint selection or add a sentence justifying the difference (m3). | Methods text updated. |
| B5 | Move SHAP to an appendix and shorten (m4). | Main text ≤1 paragraph on SHAP. |

### Tier C — Do not do for this paper

- EIA-930 hourly / cold-start / Ditto experiments (separate paper).
- New architectures or tuning aimed at making the hybrid "win".
- Privacy, deployment, latency or network-traffic claims.
- Equal-byte compression studies.

### Suggested order

A4, A5 (no training, hours) → A3 (small runs) → B1/B2 if pursued → A1, A2, A6, A7, A8 (writing, after numbers are final) → A9, A10, A11 (author actions).

### Final check before submission

- Every number in abstract, tables, captions and conclusion traces to one run bundle.
- No sentence claims a gain that a paired interval does not support.
- Reference list verified entry by entry.
- Scope check: the cover letter describes a reproducible re-evaluation of a published approach, not a new framework.
