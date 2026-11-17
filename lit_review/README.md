# Verified literature review

Search/reading dates: 2026-11-10 to 2026-11-11, extended 2026-11-16 (America/New_York; some logs use UTC). The latest [targeted assessment](closure_20261116/README.md) explains the review boundary.

- query_log.csv: 71 logged searches, attempts and targeted primary-source lookups. Lookup responses are distinguished from database hit counts; unavailable counts remain UNKNOWN.
- search_flow.json: the original 774 OpenAlex returns and 735 unique IDs, followed by publication-version merges and explicit/backward additions. The paper map remains 744 records.
- screening_log.csv: 38 inspected reports included, one inspected exclusion, one access-blocked required seed and 704 title-screened context records not selected for full text. The prior_decision field preserves the original queue stage. Context is not a full-text exclusion.
- extraction.csv: 38 included full texts, one required access-blocked seed and two separately labeled primary artifacts. Thirty-four included energy reports and four mandatory method/metric seeds represent 37 study families.
- novelty_matrix.md: ten selected close inspected papers, page-level overlap evidence, and two direct primary artifacts that further narrow the claims.
- claims_final.md: supported post-evaluation contribution and outcome wording; no priority or general federation-superiority claim.
- references_verification.csv: 49 metadata-verified bibliography entries. Full-text read status is separate from metadata verification.

Four new entire readings examine system-load covariate uncertainty, cross-grid benchmarking, utility short-context forecasting and donor-excluded national transfer. The pinned surge model card and Chang EIA-930 deposit/README are inspected as artifacts, not peer-reviewed papers or independently reproduced performance.

Third-party full texts and raw API snapshots remain in the ignored cache. Retrieval is not reading. The closure helper obtained 16 PDFs from 33 priority lookup records, but only four explicitly inspected additions enter the full-text set.

Rebuild count tables and bibliography from committed evidence:

```powershell
.venv/Scripts/python.exe lit_review/export_review.py
```

This is a bounded targeted review. Institutional database access and complete Scholar/publisher exports remain unavailable. Tang et al. (10.1016/j.apenergy.2023.120860) still has inaccessible full text after a new publisher/OpenAlex/Semantic Scholar check. Its protocol remains UNKNOWN. Neither unread context nor inaccessible papers support an absence claim.

The November 16 literature extension follows completed H1/H2 scoring and changes only positioning; frozen models, data cohorts, predictions, criteria and findings remain unchanged.
