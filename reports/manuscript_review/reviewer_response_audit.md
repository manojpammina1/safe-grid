# Audit of the twelve supplied reviewer responses

The clean manuscript was checked against the reviewer responses and available
legacy code. “Completed” below means the stated text correction is present; it
does not mean the associated experiment has been reproduced. No DOCX revision
is represented as completed by this audit. Page locations are UNKNOWN because
the packaged renderer failed: LibreOffice is unavailable in the configured
Windows runtime and Word is not registered. Section/table/figure references are
provided instead. The original DOCX files and existing `results/` were untouched.

| Original issue | Section or object | Finding and required modification | Reason | Status |
| --- | --- | --- | --- | --- |
| 1 Model name | Abstract; 3.3; Table 4 | Abstract now says CNN–Attention–GRU, but Table 4 still says 1D-CNN-GRU. The available notebook contains attention, but table-to-checkpoint attribution is unverified. | Consistent naming requires actual architecture provenance. | Partially Completed |
| 2 Contradictory performance attribution | Tables 4/5; Figure 2 discussion | Both sets of numbers remain; Figure 2 discussion still calls the Table 4 model federated. Label the distinct configurations after reproducing their prediction files. | The supplied response did not remove the contradictory attribution. | Author Input Required |
| 3 Explained model | 3.4; Figure 3; 5.2 | Caption/prose now call it the hybrid, while the embedded image explicitly says Random Forest. Restore the actual identity or regenerate a supported figure; map the real features and lags. | A caption change cannot turn RF explanations into hybrid explanations. | Author Input Required |
| 4 Unsupported graph claim | Title; Introduction | Revised title removes Graph; a generic temporal/graph-pipeline challenge remains in background prose. Preserve the requested revised title and avoid implying a graph experiment. | No graph experiment is established. | Partially Completed |
| 5 Multi-domain wording | Abstract; 1.3; 3.1 | Main contribution wording is narrowed to multiple smart-grid datasets. Keep broad AI background distinct from demonstrated generalization. | Three electrical datasets do not show generalization across application domains. | Completed |
| 6 Risk-aware module | 3.5; 5.3 | Section renamed Pruning-Based Communication Optimization, but its claimed communication benefit remains unsupported. | Renaming addresses the risk-objective issue, not the missing measurement. | Partially Completed |
| 7 Split proportions | 3.2; pseudocode | Proportions now read 70/15/15. Prose still describes normalization/windowing before splitting; code contains multiple split paths. Verify actual chronological, train-only execution. | Correct percentages alone do not establish absence of leakage. | Partially Completed |
| 8 Missing values | Table 1; 3.2 | Table states pre-preprocessing zero-null counts and prose says no imputation was required for these features. Identify the dataset/version and provide separate information for the other two. | A selected-feature table is not a three-dataset missingness audit. | Partially Completed |
| 9 Actual hardware | Table 3 | Generic Intel/AMD and Windows/Linux alternatives remain despite the response saying the table was corrected. Replace with authenticated original run metadata. | Present machine details cannot prove an earlier experiment's environment. | Author Input Required |
| 10 Quantified communication | Table 5; Abstract; 3.5; 5.3; Conclusion | Responses admit measurements were absent; clean text still asserts reduction and table says High/Low. Remove demonstrated-reduction language unless traceable encoded-byte measurements support it. | Parameter exchange and sparse numerical values are not measured bandwidth reduction. | Author Input Required |
| 11 Privacy precision | 1.2; objectives; pseudocode; Table 5; Conclusion | Some locality wording improved, but privacy-preserving/high-privacy claims remain. Use locality terminology and state absence of a demonstrated formal guarantee. | FL alone is not a formal privacy mechanism. | Partially Completed |
| 12 Academic language | Throughout | Numerous grammar, repetition and attribution problems remain. Edit after the run/provenance decisions, preserving genuine uncertainty and all authenticated numbers. | Polished prose cannot resolve unverified experiments. | Partially Completed |

The original article is not ready for submission on this evidence. The separate
Paper B study has its own corrected implementation and locally frozen analysis
plan. Its results must be reported as a separate evaluation, with their own
datasets, models and limitations.
