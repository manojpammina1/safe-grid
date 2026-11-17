# Updated overlap matrix from inspected full texts

Updated 2026-11-16. Ten selected close papers from the bounded review are compared below. This is not an exhaustive ordering. “Not established” concerns the inspected protocol, not all literature. Locations are PDF pages, except Fay's journal page.

LA = input/evaluation audit; BR = reusable benchmark; CS = limited-history or unseen-target forecasting. Positive/partial cells give short quotations and locations.

| Inspected source | LA | BR | CS | Breakdown | Consequence |
|---|---|---|---|---|---|
| [Kaljevic et al.](https://arxiv.org/abs/2610.07232) | partial: “we add noise”, p2; absent/perfect/noisy covariates | partial: “newly constructed CAISO dataset”, p2; executable release not established | donor-excluded onboarding not established | no FL in protocol | System-load covariate uncertainty and operator-forecast inputs precede us. Distinguish archived HRRR from synthetic perturbations. |
| [Hertel et al. cross-grid benchmark](https://arxiv.org/abs/2607.15705) | partial: “not available at the forecast time”, p11 | yes: “predictions of all evaluated models”, p11 | partial: “one month context”, p9 | no FL in protocol | Operator benchmarks, public predictions and per-series comparisons exist. Extend the precise timing/onboarding protocol. |
| [Pendyala et al.](https://arxiv.org/abs/2609.06656) | partial: “with and without covariates”, p3 | public inputs; executable release not established | yes: “from 5 to 30 days”, p5 | ICL, no federation | Utility short-history forecasting exists; their day-based horizon differs from our hourly task and training-history grid. |
| [Tzortzis et al.](https://doi.org/10.3390/math12010019) | archive timing audit not established | public inputs; executable release not established | yes: “All-but-One”, p10 | partial: “Baseline”, “All-but-One”, “Cluster-but-One”, pp9-10 | Target exclusion and national transfer exist. No first operator-scale donor-exclusion claim. |
| [Ristovska et al.](https://doi.org/10.1016/j.egyai.2026.100815) | archive timing factorial not established | partial: “Data and code are available”, p18 | yes: “Cold-start buildings are excluded”, p9 | partial: “federation gain” / “personalization gain”, p16 | Building cold-start FTL and effect breakdown precede us. Ratios alone are not conceptual novelty. |
| [BuildingsBench](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf) | weather factorial not established | yes: “All datasets and code can be accessed”, p1 | partial: “6 months of data has been collected”, p8 | federation not established | Transfer benchmarks and strong tree controls exist; dataset size alone is not the distinction. |
| [Fay and Ringwood](https://doi.org/10.1109/TPWRS.2009.2038704) | yes: “weather forecast error causes approximately 1% deterioration”, p1757 | not established | not established | not established | Weather-oracle inflation is established. LA is an extension at BA scale with FL arms. |
| [Widmer et al.](https://doi.org/10.1016/j.egyai.2023.100253) | archive timing audit not established | partial: “publicly available set of smart meter readings”, p7 | partial: “inference only on new and unknown households”, p7 | yes: “differential comparison”, p10 | Paired local/centralized/federated/personalized analysis exists. |
| [Barja-Martinez et al.](https://doi.org/10.1109/TIA.2024.3462668) | release-time verification not established | not established | partial: “historical data ranging from 0.5 to 6 months”, p7 | partial: “three learning frameworks”, p7 | History sensitivity and local/global/personalized comparisons exist; target exclusion is not inferred. |
| [Moon et al.](https://doi.org/10.3390/en13040886) | archive timing audit not established | not established | yes: “each building except the target building”, p1 | federation not established | Donor-excluded tree-based cold start exists at building scale. |

## Additional primary artifacts

- [Pinned surge-fm-v3 card](https://huggingface.co/Tylerbry1/surge-fm-v3/blob/92e3f180d8bad6864ce1d24ec4f05ac5d2f0f309/README.md), Feeding covariates and Correction notice: BA forecast weather, future observations, duplicate-row/positional-lag and unpinned-window concerns. Not peer reviewed; we verify the card's contents, not its performance. A first-BA-audit claim is inappropriate.
- [Chang's version 1.2 deposit](https://doi.org/10.5281/zenodo.24049915), primary record and complete archive README: EIA-930 comparator and demand-definition checks. The associated manuscript was not present in the inspected archive; its methods/results remain unverified. No external raw observations or results were used to retune SAFE-GRID.

## Resolution

Fay triggers the LA extension rule, reinforced by Kaljevic and surge. Operator transfer, cold start and open forecasting benchmarks are established. No claim depends on an empty combination of cells. Report the exact joint protocol, independent reproduction and mixed findings, including the pooled-hybrid control. The blocked Tang seed and unread context prohibit exhaustive priority claims.
