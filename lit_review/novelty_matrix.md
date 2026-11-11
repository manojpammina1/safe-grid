# Novelty matrix from verified full texts

Reviewed 2026-11-10 to 2026-11-11. This matrix compares the ten closest **accessible,
fully inspected** reports. It is not a claim that the search is exhaustive.
Tang et al. (2023), a required and potentially close seed, remains unresolved:
publisher metadata match, but the full text was inaccessible. Its detailed
protocol is UNKNOWN and does not support an absence or priority claim.

Here, **LA** means input/evaluation auditing, **BR** means an open forecasting
benchmark, **CS-cold-start** means limited-history or unseen-client prediction,
and **CS-breakdown** means comparisons that separate sharing, federation or
personalization. A checkmark means the general contribution already exists;
`partial` identifies a related component, not the entire SAFE-GRID protocol.
`not demonstrated` means not demonstrated in the inspected text, not proof that
the authors never addressed it elsewhere. PDF page numbers are one-based;
Fay uses journal page numbers.

| Verified report | LA | BR | CS-cold-start | CS-breakdown | Implication for SAFE-GRID |
|---|---|---|---|---|---|
| [Ristovska et al., 2026](https://doi.org/10.1016/j.egyai.2026.100815) | not demonstrated: no archived weather availability audit | partial: “Data and code are available”, p18 | partial: “Cold-start buildings are excluded”, p9 | partial: “federation gain” and “personalization gain”, Eq12, p16 | Building-level cold-start FTL and decomposition are direct precedents. Extend to operator-scale, forecast-time-valid inputs and paired BA harm analysis. |
| [BuildingsBench, Emami et al., 2023](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf) | not demonstrated: univariate/calendar protocol, no oracle factorial | ✓: “All datasets and code can be accessed”, p1 | partial: “6 months of data has been collected”, p8 | not demonstrated: no federation | A general load-transfer benchmark and strong LightGBM control already exist. The proposed benchmark distinction is real operators, input-timing evidence and the specified FL protocol. |
| [Fay and Ringwood, 2010](https://doi.org/10.1109/TPWRS.2009.2038704) | partial: “weather forecast error causes approximately 1% deterioration”, p1757 | not demonstrated | not demonstrated | not demonstrated | Triggers the specified decision rule: weather-inflation analysis must be framed as an extension at BA scale with FL arms. |
| [Widmer et al., 2023](https://doi.org/10.1016/j.egyai.2023.100253) | not demonstrated: no forecast/oracle timing factorial | partial: “publicly available set of smart meter readings”, p7 | partial: “inference only on new and unknown households”, p7 | partial: “differential comparison”, p10 | Paired comparison of local, centralized, federated and personalized methods precedes SAFE-GRID. Public input data alone are not a released executable benchmark. |
| [Taik and Cherkaoui, 2020](https://doi.org/10.1109/ICC40277.2020.9148937) | not demonstrated | not demonstrated | partial: “20 are left for further evaluation”, p4 | partial: “Personalization”, p3 | Excluded-household inference and local fine-tuning are established; BA onboarding and the target-history grid are extensions. |
| [Briggs et al., 2022](https://doi.org/10.1109/OAJPE.2022.3206220) | not demonstrated: historical weather, not a weather-oracle factorial | not demonstrated | not demonstrated: target clients participate in source training | partial: “treat FL or FL+HC as a pre-training task”, p8 | FL, clustering, local training and fine-tuning comparisons are established. Do not describe a general personalization decomposition as new. |
| [Barja-Martinez et al., 2025; online 2024](https://doi.org/10.1109/TIA.2024.3462668) | not demonstrated: weather release times unspecified | not demonstrated | partial: “historical data ranging from 0.5 to 6 months”, p7 | partial: “three learning frameworks”, p7 | Limited-history and local/global/personalized sensitivity analyses already exist. Their clients are not shown excluded from pretraining. |
| [Bose et al., 2024](https://arxiv.org/abs/2404.01517) | not demonstrated | partial: “NREL ComStock repository”, p1 | not demonstrated | partial: “only shared layer parameters are communicated”, p2 | Personalized layers, communication reduction and public building inputs precede SAFE-GRID; no operator onboarding is demonstrated. |
| [Moon et al., 2020](https://doi.org/10.3390/en13040886) | not demonstrated | not demonstrated | partial: “each building except the target building”, p1 | not demonstrated: no FL | Donor-excluded cold-start load transfer using strong tree methods is established, even with one day of target history. |
| [Hooshmand and Sharma, 2019](https://doi.org/10.1145/3307772.3328284) | not demonstrated | not demonstrated | partial: “four months worth of data”, p3 | not demonstrated: no FL | Pretraining, zero-shot inference, target fine-tuning and train-derived target scaling are established. |

The Ristovska decomposition uses a different mathematical construction from the
SAFE-GRID paired ratios; the general idea of separating these contributions is
already present. Neither a new name nor a change from differences to ratios
justifies a new general decomposition claim.

The benchmark contribution remains proposed until the later release tasks,
standalone scoring reproduction, licence approval and DOI reservation are done.
Current development-only outputs do not establish that release claim.
