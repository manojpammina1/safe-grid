# Verified literature review

Search and reading: 2026-11-10 to 2026-11-11 (America/New_York; some logs use UTC).

- `query_log.csv`: 53 logged searches/attempts, including the eight specified
  questions. Failed, unavailable or unexportable counts remain UNKNOWN.
- `search_flow.json`: 774 OpenAlex returned records, 735 unique OpenAlex IDs,
  followed by known-version merging and explicit/backward-search additions.
- `screening_log.csv`: 744 records with decisions and reasons. Thirty-four
  inspected reports are included, one inspected thermal-control report is
  excluded, and the remaining records are explicitly pending or not prioritized.
  Automated title triage is not described as manual full-text screening.
- `extraction.csv`: 34 included full texts plus one visibly unresolved required
  seed. Thirty included reports concern energy forecasting; four are mandatory
  method/metric seeds. Fay and Ringwood (2010) is a documented backward-search
  timing exception. The CCNC and extended journal reports by Rahman belong to
  the same study family: 34 reports represent 33 families.
- `novelty_matrix.md`: ten closest accessible full texts, with evidence pages
  and short quotations for overlapping contributions.
- `claims_final.md`: exact scope sentences permitted before sealed evaluation.
- `references_verification.csv`: all 43 bibliography entries verified against
  publisher/proceedings/arXiv metadata; read status and source hashes separate
  metadata verification from full-text inspection.

Fifty PDFs were retrieved among 75 local candidate records; retrieval is not
reading. Two additional inspected sources use browser full-text transcripts
(Ristovska and Tashman); Tashman's browser retrieval is outside those 75 local
candidate records. The third-party full texts and raw API responses are ignored
by Git and are not redistributed with the code.

Rebuild the tables, count summary and bibliography from the committed evidence:

```powershell
.venv/Scripts/python.exe lit_review/export_review.py
```

The export consumes recorded reading decisions; it does not infer that a paper
was read because its PDF exists. The original title triage and source retrieval
are preserved in the screening and query logs, rather than silently rerun
against changing databases.

This is a bounded evidence review, not an exhaustive systematic review.
Institutional databases and complete Scholar/publisher exports were unavailable.
Tang et al. (2023), DOI 10.1016/j.apenergy.2023.120860, has verified metadata but
inaccessible full text. Its detailed protocol remains UNKNOWN and is not used
to support a novelty or absence claim. The review specifically rejects
unconditional first-paper and novel-general-decomposition claims.
