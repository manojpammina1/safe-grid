# Literature review protocol and limits

Extension 2026-11-16: targeted full-text comparison adds Kaljevic, Hertel,
Pendyala and Tzortzis, and separately examines the pinned surge model card and
Chang's EIA-930 deposit/README. The entire existing search map received title
screening, but contextual records not selected for full texts are not exclusions.
See closure_20261116/README.md. The update follows completed H1/H2 scoring;
it changes positioning, not frozen analyses or results.

Review date: 2026-11-10 (America/New_York); timestamps in downloaded source logs
may use UTC on 2026-11-11. Search window: 2017–2026. Requested foundational
method/metric papers outside the energy-specific inclusion rule are retained
as explicitly labelled methodological seeds, not counted as new energy studies.
Backward citation checking also retains seminal pre-2017 timing studies when
they directly invalidate a proposed priority claim. In particular, Fay and
Ringwood (2010) is eligible as a documented backward-search exception; the
2017 lower bound must not be used to hide that precedent.

The eight questions are those in the author-supplied Novelty Workstreams Spec.
`query_log.csv` records the actual query syntax, endpoint, HTTP outcome, total
reported hits, returned records and failure reason. OpenAlex is an additional
fallback; its broad relevance search counts are not Boolean matches to the
original queries. Failed sources have UNKNOWN counts. Counts are database
snapshots, not estimates of the number of eligible studies.

Screening separates automated title triage, manual eligibility assessment,
retrieval and full-text reading. A downloaded PDF is not evidence that it was
read. `reading_notes.json` is populated only after the main text and relevant
appendices have been inspected. `extraction.csv` distinguishes explicit absence
from unclear or unreported information. Public input data do not by themselves
establish that a paper released a benchmark or executable code.

Full texts remain in the ignored local cache, with source URLs and SHA-256
digests in the verification export. Metadata come from DOI registration,
publisher/proceedings pages or the matching arXiv record. An author manuscript
with a changed published title is identified as such; duplicated preprint and
published records are one study. No abstract-only source supports an absence
or priority claim.

Decision rules (fixed before finalizing extraction):

1. A verified BA/utility cold-start FL study with forecast-time-valid weather
   makes CS an explicit replication or extension of that study.
2. A verified system-load realized-versus-issued-weather inflation analysis
   makes LA an extension at BA scale with the listed FL arms.
3. Regardless of search outcome, avoid unconditional “first” claims. State
   the concrete audit and onboarding protocol that SAFE-GRID evaluates.
4. Building-level cold-start FL and pooled-versus-federated comparisons already
   have precedents. Cite those precedents and limit any distinction to the
   actual operator-level design, timing evidence and paired harm analysis.

Access limitations must remain visible in the final claims. Institutional
Scopus/Web of Science access and an exhaustive Google Scholar first-100
retrieval are not assumed. An inaccessible seed remains UNKNOWN, never a
fabricated citation or a silently excluded competing result.
