# Safe-Grid review package

Manuscript: **Safe-Grid: Input Timing and Cold-Start Transfer in Day-Ahead Load
Forecasting**. The prefix is unnumbered. Paper B remains the internal study ID.

This package supports independent review of the completed hourly EIA-930 study
and its literature positioning. It is a research review package, not a journal
submission, public benchmark deposit or acceptance claim.

Authors in order: **Sai Kalyani Rachapalli** (first and lead author),
**Siddhartha Patnala**, **Manoj Pammina**. The research was self-funded.
Contacts and the author-supplied ownership statement are recorded in
[authors.yaml](../../paper/authors.yaml). Affiliations and corresponding-author
designation remain unconfirmed.

The review branch is `feature/phase-2-review`. The [draft pull request #2](https://github.com/sai-kalyani-22/SAFE-GRID/pull/2)
and [private draft release](https://github.com/sai-kalyani-22/SAFE-GRID/releases/tag/untagged-14ec1b2e25451401cbb3)
provide the review materials. Exact uploaded assets and server-verified hashes
are in the [upload receipt](github_upload.json). See [commits](COMMITS.md).

## Start here

| Review question | Evidence |
|---|---|
| What does the paper claim and find? | [Manuscript](PAPER_B.md), [11-page PDF](PAPER_B_REVIEW.pdf) |
| Are all outcomes and per-BA tables visible? | [Preserved complete numerical report](RESULTS.md), [evidence index](EVIDENCE_INDEX.md) |
| What overlaps with previous work? | [Updated ten-paper matrix](../../lit_review/novelty_matrix.md), [claim limits](../../lit_review/claims_final.md), [bounded review assessment](../../lit_review/closure_20261116/README.md) |
| Can the release reproduce the numbers without training code? | [Independent acceptance](../benchmark_full/README.md), [acceptance JSON](../benchmark_full/acceptance.json) |
| What changed after the TKDE rejection? | [Editorial decision mapping](EDITORIAL_DECISION.md) |
| Which venue fits and what author details are missing? | [Journal assessment](JOURNAL_ASSESSMENT.md), [submission text drafts](SUBMISSION_DRAFTS.md) |
| Were settings or original results changed? | [Validation receipt](validation.json), [test log](pytest.txt), [PDF layout check](pdf_qa.json) |
| What changed for the title and branch rename? | [Title-update integrity checks](title_update.json), [manuscript citation](../../paper/manuscript_citation.bib) |
| Where are the uploaded assets and exact hashes? | [GitHub upload receipt](github_upload.json) and [artifact index](EVIDENCE_INDEX.md) |

## Findings and reproducibility

The selected 30-day local-LightGBM/fine-tuned-FedAvg hybrid meets the approved
criteria in H1 and H2. The 90-day criterion and full-history Ditto criterion fail.
The pooled-hybrid control has similar median accuracy, so the findings do not
establish federation-specific superiority. Ratios, confidence intervals, harm
definitions, Holm tests, original fixed-arm secondary results and compute-budget
limits are all retained, including unfavorable outcomes.

The independent scorer reproduced **225 baseline entries and 28 analysis tables**.
All 1,485 summary metrics matched at six decimal places. The full isolated
test suite passed **171 tests**, with zero failures and two existing NumPy warnings.
No new fitting or scoring was performed for this literature/authorship update.
All manuscript numerical table lines, the approved plan hash and all 34 protected
pre-existing results files are unchanged.

## Literature assessment

There are 38 fully inspected reports in 37 study families and 49 metadata-verified
bibliography entries. Four newly inspected papers establish direct precedents
for system-load covariate uncertainty, multi-grid benchmarking, short-context
utility forecasting and donor-excluded national transfer. The pinned surge card
and Chang EIA-930 replication deposit are additional primary artifacts.

The 281-record manual-title backlog was reviewed. Of the complete 744-record
map, 704 remain context not selected for full-text inclusion. They are not
full-text exclusions. Tang et al. remains inaccessible after primary-source
and open-access-index checks, with protocol details UNKNOWN. This is a bounded
review and supports extension claims, not an exhaustive first-study claim.

## Artifact handling

The approximately 888 MB benchmark archive preserves the independently verified
v1 candidate bytes. Its historical author placeholders are superseded for this
review by [the current author record](../../paper/authors.yaml) and
[updated citation metadata](../../benchmark/release_docs/CITATION.cff); the
archive has not been silently repackaged. The separate review-evidence ZIP
contains these updates, literature evidence, manuscript, figures and portable
tables. The code and small evidence are on the review branch; large data and
prediction files are release attachments, outside Git history.

The current review addendum is `Safe-Grid-review-evidence-20261116-v2.zip`, with
the unnumbered title and current branch links. Earlier archives retain their
original bytes. [Manuscript citation](../../paper/manuscript_citation.bib) and
[title metadata](../../paper/manuscript_metadata.json) describe this paper;
the benchmark working name remains SAFE-GRID-DA20.

The GitHub repository is private. Draft-release assets require repository write
access to view; no collaborator invitations or permission changes were made.
No journal submission, public Zenodo deposit or public release has occurred.

The original three-dataset Word manuscript is a separate unfinished study.
Paper B cannot authenticate its tables or SHAP image. Its clean/tracked Word
revisions remain subject to the [original author queries](../manuscript_review/outstanding_author_queries.md).
The untracked review-docs folder remains author-owned and is not uploaded wholesale.
