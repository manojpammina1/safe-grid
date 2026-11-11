# Outstanding author queries for the supplied manuscript

The supplied three-dataset CNN/attention/GRU manuscript and the approved hourly
EIA-930 Paper B study are different experiments. The latter cannot authenticate
the former's tables, architecture or SHAP figure. These queries concern the
supplied clean manuscript and its accompanying responses, inspected 2026-11-11.
No experimental value has been changed to improve a result.

1. **Identify the runs behind Tables 4 and 5.** Provide the exact code commit,
   executed notebook, immutable dataset hashes, saved target/prediction pairs,
   dates, target units, checkpoint and seed for each row. The supplied Table 4
   hybrid has R² 0.671873 / MAE 5794.173897 / RMSE 7947.191124; Table 5's
   centralized ensemble has 0.620414 / 6350.250431 / 8547.669121 and its
   federated configuration has −2.290161 / 18315.867856 / 25165.244135.
   Available `legacy/v1_results/model_comparison.csv` reports different values
   (for example hybrid R² 0.4603345534429102); it does not establish the provenance
   of the supplied numbers. Reproduce each table from its own predictions before
   deciding whether it belongs in a submission.

2. **Confirm architecture separately for each result.** The available notebook's
   `build_cnn_gru_attention_model` contains Conv1D, multi-head attention and GRU
   layers. Its later federation section also uses a distinct GRU template. Which
   builder/checkpoint generated each supplied row? Do not label all of them
   CNN–Attention–GRU or attribute Table 4 to federation without the run mapping.

3. **Provide a dataset manifest for all three sources.** Confirm original download
   URLs/versions and access dates, raw file hashes, row counts, periods, original
   and modeled sampling frequencies, target names/units, input channels, missing
   values and exclusions. The current three aligned daily CSVs are derivatives;
   they do not alone authenticate the exact original versions. Explain any daily
   aggregation and how energy and mean-power quantities were kept distinct.

4. **Verify harmonization and client allocation.** State whether the datasets
   are three distinct clients or are partitioned further, whether all clients
   share input/target semantics, the common input shape, client-specific scalers,
   weighting, and whether results are per client, pooled or macro averages.
   One dataset's feature/null table cannot describe all three datasets.

5. **Provide a leakage-free execution trace.** Confirm target-date-based 70/15/15
   chronological splits; training-only imputation and scaling; causal windows
   with distinct target dates; known-at-origin feature availability; and tuning
   on validation only. The archived notebook contains an earlier 80/20 PSO split
   and a later 70/15/15 evaluation path. If those paths share the same series,
   the earlier validation tail can include the eventual test tail. Later cells
   include revised train-only scaling. Identify the executed path and eliminate
   this ambiguity; do not infer that the original experiment used the corrected
   path merely because that code exists now.

6. **Resolve Figure 3's actual explained model.** The embedded image itself reads
   “SHAP Bee Swarm Plot - Random Forest”; changing its caption to the hybrid is
   insufficient. Supply the producing script, explained checkpoint, explainer,
   background/sample selection, exact flattened feature/lag ordering and the
   Feature_299/221/etc. mapping. If this is a surrogate, supply fidelity evidence;
   otherwise regenerate explanations for the claimed model. The notebook has
   multiple later explainability paths and does not authenticate this image's
   feature indexing by itself.

7. **Confirm PSO settings from the actual search trace.** The available notebook
   contains an 8-particle, 10-iteration search with a 20-epoch candidate cap,
   but its link to the supplied table is unverified. Provide the actual bounds,
   discrete conversion rules, objective, validation dates, early-stopping rule,
   random seeds and selected configuration. A PSO benefit requires a suitable
   matched-budget control rather than attribution from one optimized run.

8. **Confirm the actual federated schedule.** Provide client count, participation,
   rounds, local epochs, batch size, learning rate, optimizer reset/state,
   initialization, aggregation weights, checkpoint rule, model architecture and
   whether pruning occurred before serialization/upload. Explain underperformance
   only through tested controls; heterogeneity or pruning are hypotheses until
   supported by experiments.

9. **Authenticate baseline comparisons.** Supply the same held-out target dates
   and units for ARIMA/ANN/BiLSTM/GRU/LSTM, scaler inversion, tuning budgets,
   convergence/exception logs and predictions. Strongly negative R² means worse
   squared error than the evaluation-set mean, not proof of a particular failure
   mechanism. The later archived baseline values differ from the supplied table.

10. **Provide the original run environment.** The supplied Table 3 still lists
    generic CPU/OS alternatives despite the response saying this was corrected.
    Confirm exact CPU, GPU, memory, OS and package/CUDA/cuDNN versions from that
    run. The current Paper B machine/environment cannot retrospectively prove
    the hardware/software used for the supplied experiments.

11. **Resolve communication and privacy claims.** The responses acknowledge that
    original communication measurements were not recorded, but the clean text
    and Table 5 still assert reduced/low communication. Supply actual encoded
    model bytes and round/client accounting or remove demonstrated-reduction
    language. Dense zero-valued weights do not by themselves reduce payload size.
    Distinguish model/data locality from formal privacy; identify any implemented
    secure aggregation or DP mechanism and a valid threat/accounting model before
    asserting such guarantees. The approved Paper B study makes no such claim.

12. **Confirm submission and release metadata.** Provide final author names/order,
    affiliations, contributions, funding/conflicts, target venue and any employer
    review requirements. Confirm whether the deliverable is a corrected original
    article, the separate daily re-evaluation (Paper A), or the hourly study
    (Paper B). Public code/data release additionally needs the repository owner's
    consent and source-licence sign-off. Benchmark DOI is UNKNOWN until a real
    draft record is reserved in an authenticated account; the input archive DOI
    10.5281/zenodo.23856424 must not be substituted.

## Evidence locations

- Supplied clean and tracked DOCX files and reviewer responses in the user's
  Downloads folder; their text/images were extracted read-only under
  `outputs/manuscript_review/` for inspection.
- `legacy/v1_notebook/final_update_feder.ipynb`, especially the architecture,
  preprocessing/PSO, revised federation and SHAP cells.
- `legacy/v1_results/model_comparison.csv` and `fl_vs_centralized.csv`.
- Embedded Figure 3 SHA-256:
  `57fbe82c4440908827b5d366b4e7aa46d2b9c9dcb21dc72370ab07d47af2a9d3`.
- Approved independent hourly plan: `configs/prereg_b.yaml`, SHA-256
  `87cab68c5f8c804ee10f1538beb16a3909f8b948cb8cdafc2eeb0c1f053c7d23`.

Page numbers are UNKNOWN pending a verified render of the supplied DOCX. Source
sections/table/figure numbers are retained rather than inventing page locations.
