# SAFE-GRID Experimental Verification Report

The new run supports a retrospective three-dataset comparison. It replaces the original headline figures with metrics calculated from **43,449 timestamped forecasts in 167 client–model–seed groups**. The fixed Victoria hybrid beat weekly naive, but LightGBM had the lowest Victoria error. The comparison did not establish an advantage from attention, and the PSO-selected configuration had higher Victoria test MAE than the fixed hybrid. Dense FedAvg trailed both matched GRU controls on macro seasonal MASE. Sparse update encoding reduced two-way payload by about 40% and increased macro error under the chosen configuration.

## Provenance of the original and replacement results

The supplied clean manuscript, prior tracked revision, reviewer responses, archived notebook, aligned data, saved evaluation files and accessible repository history were examined. The original experiment checkpoint and prediction records behind the submitted figures were not recovered. The new benchmark is a PyTorch reimplementation on the checked-in daily archives, with a different common input set and explicit forecast origin. It evaluates a reproducible replacement experiment.

The additional sibling checkout, `safe-grid-commercial`, was reviewed separately. Its demo manifest identifies a 2024 EIA-930/NOAA hourly day-ahead holdout covering 20 balancing authorities. The output folder contains a shadow Ridge pilot smoke test using a synthetic fixture, with 20 training rows and four hourly test rows. Neither artifact set matches the three daily series or the submitted metrics. No original checkpoints, datasets or timestamped results for the manuscript were found in that checkout.

| Original row | Submitted R² | Submitted MAE | Submitted RMSE | Legacy saved R² |
| --- | --- | --- | --- | --- |
| Proposed forecaster | 0.671873 | 5794.173897 | 7947.191124 | 0.4603345534 (centralized CNN-Attention-GRU) |
| Centralized ensemble | 0.620414 | 6350.250431 | 8547.669121 | 0.6200094734 (RF/GB/GRU ensemble) |
| Pruned federated model | −2.290161 | 18315.867856 | 25165.244135 | 0.3717914030 (Victoria client) |

The historical values remain here for traceability. The revised manuscript uses the new results, with a same-architecture pooled GRU control in the federated comparison. The earlier notebook also globally fit Victoria imputation and used a preliminary PSO validation period containing dates later used as test dates. Those paths were excluded from the new preprocessing and selection.

## Data and held-out protocol

One simulated client represents each daily dataset. Reindex to a daily calendar, retain only targets preceded by 48 consecutive days and omit windows touching a gap. Use prior demand and sine/cosine of weekday and day of year. Exclude price, weather and recorded holiday fields. Fit min–max demand scaling on the dates used by training inputs and targets. Split eligible target dates at floor(0.70n) and floor(0.85n). Freeze the model selected on validation before test scoring. Earlier observed values can enter later forecasts through the rolling history, under the assumption that daily demand is available at day close.

| Client | Unit | Aligned rows | Calendar gaps | Training | Validation | Testing |
| --- | --- | --- | --- | --- | --- | --- |
| Victoria | MWh | 2103 | 0 | 1438 (2015-02-21 to 2019-01-28) | 308 (2019-01-29 to 2019-12-02) | 309 (2019-12-03 to 2020-10-06) |
| Panama | MW | 2000 | 0 | 1366 (2015-02-23 to 2018-11-19) | 293 (2018-11-20 to 2019-09-08) | 293 (2019-09-09 to 2020-06-27) |
| Household | kWh | 1430 | 9 | 808 (2007-02-05 to 2009-06-10) | 173 (2009-06-11 to 2010-03-08) | 174 (2010-03-09 to 2010-11-26) |

The Victoria publisher defines total daily demand in MWh. Panama uses daily mean national load in MW. Household uses as-recorded daily energy in kWh. Household target coverage depends on the available minute readings. The archived file lacks minute-coverage flags. The complete-window criterion yields 174 household test targets, with discontinuities. Inference cannot identify effects of any hidden partial days.

## Model selection and matched controls

- Persistence and weekly naive use the immediately preceding or seven-day-prior observation. ARIMA orders (1,0,0), (3,0,1) and (5,1,2) compete on validation MAE. A fixed-parameter filter updates its state with past observations. LightGBM selects 7, 15 or 31 leaves on validation MAE.
- The learned forecasters add a correction to weekly naive. LightGBM receives the flattened history. ANN, GRU, LSTM, BiLSTM and the hybrids use the same input window. The CNN-GRU ablation replaces the attention blocks with position-wise feed-forward blocks of comparable size. BiLSTM operates only inside the preceding window.
- The fixed CNN-Attention-GRU uses three convolution/pooling/normalization blocks, two four-head self-attention blocks, two GRU layers and a dense dropout readout. The fixed kernel is 3, convolution and recurrent widths are 24, and Adam learning rate is 0.001.
- Victoria PSO ranks candidates by their minimum validation MAE using five particles, four iterations, 12 epochs per candidate and seed 42. The candidate kernel values are 2, 3 and 5, layer widths are 16, 24 and 32, the log learning-rate range is 0.000316–0.003162, and optimizer options are Adam and RMSprop. The selected values are kernel 3, convolution width 32, GRU width 24, learning rate 0.000748 and RMSprop. The candidate trace reports validation MAE 7808.51 MWh. The final fixed and selected models use the same 24-epoch budget and the same five seeds.
- Local, pooled and federated GRUs use the same two 24-unit GRU layers and dense readout, seeds and capped per-example exposure. The federated arms use all three clients, 12 rounds, two local epochs per round, batch 128, Adam 0.001 and weighting by training-window count. Validation chooses the local epoch or shared checkpoint/round. The cap equals 24 exposures per example, although selected checkpoints can occur before the cap.
- Neural training uses seeds 42, 123, 202, 777 and 2026. MAE and RMSE are computed per client in native units. Macro seasonal MASE equally averages client scores scaled by the training lag-seven absolute error. Sample standard deviations describe seed variation. Paired block intervals describe forecast-date variability conditional on these fixed clients and configurations.

## Victoria test metrics

Native error unit is MWh. All rows use the same 309 targets. Values are mean ± sample SD for five-seed models.

| Model | MAE | RMSE | R² | Seasonal MASE | Seeds |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 6287 | 8633 | 0.610 | 0.771 | 1 |
| Pooled-GRU | 7559 ± 447 | 10123 ± 587 | 0.463 ± 0.061 | 0.927 ± 0.055 | 5 |
| ARIMA | 7643 | 10155 | 0.461 | 0.937 | 1 |
| Persistence | 8060 | 11239 | 0.340 | 0.988 | 1 |
| CNN-GRU | 8149 ± 186 | 10731 ± 400 | 0.397 ± 0.046 | 0.999 ± 0.023 | 5 |
| CNN-Attention-GRU | 8217 ± 432 | 10812 ± 521 | 0.388 ± 0.059 | 1.008 ± 0.053 | 5 |
| CNN-Attention-GRU-PSO | 8623 ± 540 | 11415 ± 524 | 0.318 ± 0.062 | 1.057 ± 0.066 | 5 |
| ANN | 8884 ± 310 | 11753 ± 432 | 0.277 ± 0.053 | 1.089 ± 0.038 | 5 |
| GRU | 9040 ± 617 | 12181 ± 984 | 0.220 ± 0.124 | 1.109 ± 0.076 | 5 |
| BiLSTM | 9372 ± 302 | 12784 ± 540 | 0.145 ± 0.071 | 1.149 ± 0.037 | 5 |
| FedAvg | 9397 ± 147 | 12861 ± 247 | 0.135 ± 0.033 | 1.152 ± 0.018 | 5 |
| FedAvg-WeightPrune10 | 9433 ± 145 | 12924 ± 243 | 0.127 ± 0.033 | 1.157 ± 0.018 | 5 |
| LSTM | 9624 ± 9 | 13241 ± 13 | 0.084 ± 0.002 | 1.180 ± 0.001 | 5 |
| FedAvg-TopK10 | 9686 ± 7 | 13357 ± 10 | 0.067 ± 0.001 | 1.188 ± 0.001 | 5 |
| Weekly-naive | 9693 | 13367 | 0.066 | 1.189 | 1 |

## Panama test metrics

Native error unit is MW. All rows use the same 293 targets. Values are mean ± sample SD for five-seed models.

| Model | MAE | RMSE | R² | Seasonal MASE | Seeds |
| --- | --- | --- | --- | --- | --- |
| Pooled-GRU | 44.35 ± 1.24 | 60.96 ± 1.09 | 0.711 ± 0.010 | 0.935 ± 0.026 | 5 |
| ARIMA | 47.30 | 61.88 | 0.702 | 0.997 | 1 |
| GRU | 47.87 ± 0.72 | 63.58 ± 0.57 | 0.686 ± 0.006 | 1.009 ± 0.015 | 5 |
| BiLSTM | 50.45 ± 1.07 | 67.00 ± 0.93 | 0.651 ± 0.010 | 1.064 ± 0.023 | 5 |
| LightGBM | 53.41 | 68.47 | 0.635 | 1.126 | 1 |
| LSTM | 54.40 ± 3.00 | 71.81 ± 3.07 | 0.598 ± 0.035 | 1.147 ± 0.063 | 5 |
| CNN-GRU | 56.29 ± 1.74 | 72.31 ± 1.53 | 0.593 ± 0.017 | 1.187 ± 0.037 | 5 |
| Persistence | 59.17 | 79.49 | 0.509 | 1.248 | 1 |
| FedAvg | 59.49 ± 1.44 | 79.23 ± 1.66 | 0.512 ± 0.020 | 1.255 ± 0.030 | 5 |
| FedAvg-WeightPrune10 | 59.55 ± 1.37 | 79.45 ± 1.66 | 0.509 ± 0.020 | 1.256 ± 0.029 | 5 |
| FedAvg-TopK10 | 61.93 ± 0.05 | 82.78 ± 0.03 | 0.467 ± 0.000 | 1.306 ± 0.001 | 5 |
| Weekly-naive | 61.95 | 82.79 | 0.467 | 1.306 | 1 |
| ANN | 63.01 ± 2.88 | 79.55 ± 3.10 | 0.507 ± 0.038 | 1.329 ± 0.061 | 5 |
| CNN-Attention-GRU | 63.94 ± 2.77 | 80.62 ± 3.48 | 0.494 ± 0.044 | 1.348 ± 0.058 | 5 |

## Household test metrics

Native error unit is kWh. All rows use the same 174 targets. Values are mean ± sample SD for five-seed models.

| Model | MAE | RMSE | R² | Seasonal MASE | Seeds |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 3.73 | 5.33 | 0.443 | 0.503 | 1 |
| ARIMA | 3.91 | 5.19 | 0.472 | 0.528 | 1 |
| Persistence | 4.18 | 6.00 | 0.295 | 0.565 | 1 |
| Pooled-GRU | 4.40 ± 0.11 | 5.99 ± 0.12 | 0.296 ± 0.029 | 0.595 ± 0.015 | 5 |
| CNN-Attention-GRU | 4.85 ± 0.17 | 6.50 ± 0.11 | 0.173 ± 0.027 | 0.655 ± 0.023 | 5 |
| CNN-GRU | 5.04 ± 0.21 | 6.62 ± 0.34 | 0.139 ± 0.088 | 0.680 ± 0.029 | 5 |
| ANN | 5.05 ± 0.06 | 7.19 ± 0.11 | −0.013 ± 0.031 | 0.681 ± 0.008 | 5 |
| FedAvg-TopK10 | 5.05 ± 0.01 | 7.29 ± 0.01 | −0.042 ± 0.003 | 0.682 ± 0.001 | 5 |
| Weekly-naive | 5.06 | 7.30 | −0.043 | 0.683 | 1 |
| BiLSTM | 5.08 ± 0.01 | 7.31 ± 0.01 | −0.048 ± 0.004 | 0.685 ± 0.002 | 5 |
| LSTM | 5.08 ± 0.02 | 7.32 ± 0.01 | −0.051 ± 0.003 | 0.686 ± 0.003 | 5 |
| GRU | 5.09 ± 0.02 | 7.31 ± 0.02 | −0.048 ± 0.007 | 0.687 ± 0.003 | 5 |
| FedAvg-WeightPrune10 | 5.17 ± 0.23 | 7.30 ± 0.20 | −0.043 ± 0.057 | 0.698 ± 0.031 | 5 |
| FedAvg | 5.23 ± 0.24 | 7.33 ± 0.21 | −0.053 ± 0.061 | 0.706 ± 0.033 | 5 |

## Macro results and paired uncertainty

| Training regime | Macro seasonal MASE | Seeds |
| --- | --- | --- |
| LightGBM | 0.800 | 1 |
| ARIMA | 0.821 | 1 |
| Pooled-GRU | 0.819 ± 0.030 | 5 |
| GRU | 0.935 ± 0.029 | 5 |
| FedAvg | 1.037 ± 0.027 | 5 |
| FedAvg-WeightPrune10 | 1.037 ± 0.025 | 5 |
| FedAvg-TopK10 | 1.059 ± 0.001 | 5 |

The paired difference is left minus right. Positive values favor the right-hand method. Victoria differences are in MWh. Macro differences are dimensionless. Intervals use 5,000 moving-block samples and are unadjusted for multiple comparisons. For each client, loss was averaged across seeds per target before resampling. The 7- and 14-date results have the same qualitative interpretation. An interval covering zero does not establish equivalence.

| Scope | Left | Right | Difference | 95% interval (7 dates) | 95% interval (14 dates) |
| --- | --- | --- | --- | --- | --- |
| Victoria | CNN-Attention-GRU | Weekly-naive | −1476 | −2455 to −640 | −2562 to −646 |
| Victoria | CNN-Attention-GRU-PSO | CNN-Attention-GRU | 406 | 94 to 760 | 96 to 792 |
| Victoria | CNN-Attention-GRU | CNN-GRU | 68 | −296 to 402 | −324 to 365 |
| Macro | FedAvg | GRU | 0.1027 | 0.0679 to 0.1460 | 0.0683 to 0.1502 |
| Macro | FedAvg | Pooled-GRU | 0.2186 | 0.1678 to 0.2661 | 0.1687 to 0.2699 |
| Macro | FedAvg-WeightPrune10 | FedAvg | −0.0006 | −0.0055 to 0.0039 | −0.0059 to 0.0039 |
| Macro | FedAvg-TopK10 | FedAvg | 0.0212 | 0.0008 to 0.0402 | 0.0001 to 0.0409 |

## Serialized communication

| Method | Mean uplink bytes | Mean downlink bytes | Mean total MiB | Uplink change | Two-way change |
| --- | --- | --- | --- | --- | --- |
| FedAvg | 959940 | 959940 | 1.831 | 0.0% | 0.0% |
| FedAvg-WeightPrune10 | 1735190 | 959940 | 2.570 | 80.8% | 40.4% |
| FedAvg-TopK10 | 192276 | 959940 | 1.099 | -80.0% | -40.0% |

These are serialized message lengths over the full 12-round budget, across all clients. The dense counterfactual encodes the same values without indices. The 10% matrix weight-pruning arm retains too many values for index-value pairs to save bytes. The top-k arm retains 10% of update coordinates, rather than 90% of model weights. All three arms use dense downlinks. The reported savings exclude network headers, metric exchange, security and transport overhead, and retransmissions. No latency or time-to-accuracy claim follows from this measurement.

## Model explanation

GradientExplainer evaluated the Victoria fixed hybrid checkpoint from seed 42 on 80 test windows with 48 training background windows. The reported SHAP magnitude sums over lags and averages over windows. Weekday cosine and annual cosine rank first and second for both the full forecast and learned correction. Demand ranks third for the full forecast. The 2,048-sample sensitivity run preserved the top rankings and reduced mean absolute additivity residuals from 1,657 to 689 MWh for the full forecast and from 1,566 to 635 MWh for the correction. Correlation among calendar features and lags and the selected background can affect the decomposition. These are model attributions, with no causal interpretation.

## Execution and verification

The execution host used an AMD Ryzen 9 3950X, 48 GiB RAM, an NVIDIA GeForce RTX 2080 SUPER (8 GiB), Windows build 26200 and Python 3.11.9. PyTorch 2.6.0+cu124 used CUDA 12.4, cuDNN 9.1.0 and GPU driver 610.88. The manifest records remaining dependency versions, dataset SHA-256 values, source hashes, split dates and train-only scales. Checkpoint hashes were sealed before evaluation.

- Seventeen targeted tests passed, including perturbing test outcomes, checking the ARIMA origin, and verifying exact message encode/decode and byte counts.
- An independent scikit-learn pass reproduced MAE, RMSE and R² for all 167 client–model–seed groups from the timestamped forecasts.
- Independent retraining produced bit-identical weights for the seed 42 fixed Victoria hybrid and top-k FedAvg checkpoint on the same host.
- The Word tracked revision was checked by reconstructing the original document body. Final pagination requires a Word-compatible renderer.

## Reproduce locally

From the SAFE-GRID research checkout with its experiment dependencies installed, use a fresh output directory. The recorded run used CUDA. CPU execution is available and can produce numerically different weights.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$run = 'outputs/publication/daily-replication-reproduce'
.\.venv\Scripts\python.exe legacy/v1_code/publication/experiment.py $run --device cuda
.\.venv\Scripts\python.exe legacy/v1_code/publication/evaluate.py $run --device cuda
.\.venv\Scripts\python.exe legacy/v1_code/publication/explain_sensitivity.py $run
.\.venv\Scripts\python.exe -m pytest legacy/v1_code/publication/test_protocol.py tests/test_metrics.py tests/test_compression.py
```

The run directory contains `manifest.json`, `sealed_checkpoints.json`, `forecast_index.csv`, `validation_selection.json`, `pso.json`, `predictions.csv.gz`, per-seed and aggregate metrics, paired intervals, communication logs, the SHAP arrays and the trained models. The model and protocol source is in `legacy/v1_code/publication/`.

## Publication scope and remaining author checks

The technical evidence supports a retrospective daily benchmark with explicit negative results and a simulated payload trade-off. Three clients and a single test period per client limit generalization. No real deployment, formal privacy, operational forecast-availability study or independently collected client validation is claimed. The final author review should confirm data lineage and release permissions, author declarations, public archive location, and journal layout. Those actions and their evidence requirements are listed in the updated Outstanding Author Queries.

Sources for the protocol and inputs include [Tashman’s rolling-origin analysis](https://doi.org/10.1016/S0169-2070(00)00065-0), [Hyndman and Koehler’s scaled-error study](https://doi.org/10.1016/j.ijforecast.2006.03.001), [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html), the [Panama dataset](https://doi.org/10.17632/byx7sztj59.1), [UCI Household dataset](https://doi.org/10.24432/C58K54), and [Victoria dataset](https://www.kaggle.com/datasets/aramacus/electricity-demand-in-victoria-australia).
