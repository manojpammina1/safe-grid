# Safe-Grid — Federated, Explainable, Differentially-Private Electricity Demand Forecasting

Reference implementation accompanying the manuscript
*"Federated Explainable Data Engineering Framework for Multi-Domain AI:
Integrating Time-Series, Graph and Risk-Aware Learning Pipelines"*.

The framework forecasts daily electrical load by combining (i) a PSO-tuned
CNN–Multi-Head-Attention–GRU encoder, (ii) Federated Averaging (FedAvg)
across three heterogeneous smart-grid datasets (Victoria AU, UCI Household,
Panama STLF) with client-side magnitude pruning for communication efficiency,
(iii) DP-SGD on each client to provide a formal (ε, δ) differential-privacy
guarantee with an RDP-accountant ε sweep, and (iv) SHAP-based feature
attribution (TreeExplainer for tabular baselines, GradientExplainer for the
deep model) aggregated across the 48-step lookback window.

---

## Repository layout

```
.
├── final_update_feder.ipynb       # End-to-end pipeline (data prep -> FL -> SHAP -> DP-SGD)
├── dataset_alignment.py           # Per-dataset loaders + unified-schema engineering
├── _post_run_patch.py             # Regenerates manuscript_v5_final.docx from result CSVs
├── manuscript_v4.docx             # IEEE-style manuscript with <run>/<pending> placeholders
├── requirements.txt               # Pinned for Python 3.11
├── setup.ps1                      # Windows one-click installer
├── setup.sh                       # Linux / macOS one-click installer
├── README.md                      # This file
├── DOWNLOAD.md                    # Raw-dataset URLs + Kaggle-CLI / manual download steps
└── data/
    └── aligned/                   # Pre-computed unified-schema daily CSVs
        ├── victoria_daily.csv     # 2,103 rows
        ├── household_daily.csv    # 1,430 rows
        └── panama_daily.csv       # 2,000 rows
```

**Reference outputs are bundled at the project root** (`*.csv` + `*.png`).
They were produced by the authors' end-to-end run and let a recipient call
`python _post_run_patch.py` immediately to produce `manuscript_v5_final.docx`
without retraining. Running the notebook overwrites them with a fresh run's
numbers, which is expected behaviour. See *§3 Reproducing the results*.

> **Note**: `dp_sgd_results.csv` may not be present in this snapshot if the
> bundle was prepared during a re-run of cell 53. Re-run cell 53 in Jupyter
> (~15 min full path, or ~5 sec fast path if the file is present) to
> generate it.

---

## 1. Data

### Pre-aligned daily CSVs (bundled)

The notebook reads three pre-computed daily CSVs from `data/aligned/`. They
all share the same 21-column schema:

```
date, demand,
min_temperature, max_temperature, rainfall, solar_exposure,
school_day, holiday,
quarter, year, month, weekday, weekend,
month_sin, month_cos, weekday_sin, weekday_cos,
demand_lag_1, demand_lag_2, demand_lag_3, demand_roll_mean_7
```

Demand magnitudes differ by four orders of magnitude across the three
sources — exactly the kind of real heterogeneity that justifies the
federated experiment:

| Dataset   | Rows  | Date range          | Demand (native units)      |
|-----------|------:|---------------------|----------------------------|
| Victoria  | 2,103 | 2015-01-04 → 2020-10-06 | 85,094 – 170,654 MW/day  |
| Household | 1,430 | 2006-12-19 → 2010-11-26 | 0.24 – 79.56 kWh/day     |
| Panama    | 2,000 | 2015-01-06 → 2020-06-27 | 888.9 – 1,464.3 MW (mean hourly) |

### Regenerating from raw sources (optional)

If you want bit-perfect reproducibility from the original sources, follow
**`DOWNLOAD.md`** — it lists the three URLs (Victoria on Kaggle, UCI Household
direct ZIP, Panama on Kaggle or Mendeley), the exact filenames the loaders
expect, both Kaggle-CLI and manual download paths, and a verification step.

After placing the three files in `data/raw/`, regenerate the aligned CSVs:

```python
from dataset_alignment import align_all
align_all(overwrite=True)   # rewrites data/aligned/*.csv
```

---

## 2. Installation — one-click

Python **3.11** is required (`tensorflow-privacy` does not yet ship wheels
for 3.13/3.14). The setup script creates `.venv`, installs everything, and
registers a Jupyter kernel named **Safe-Grid (.venv)** for VS Code /
JupyterLab.

### Windows (PowerShell)
```powershell
.\setup.ps1
```

### Linux / macOS
```bash
chmod +x setup.sh
./setup.sh
```

If Python 3.11 is not on the default search path:
```powershell
.\setup.ps1 -Python "C:\path\to\python.exe"
```
```bash
PYTHON=/path/to/python3.11 ./setup.sh
```

### After setup

```powershell
.\.venv\Scripts\Activate.ps1     # Windows
# source .venv/bin/activate      # Linux / macOS
```

CPU-only execution is supported (full notebook takes ~60–90 min). If a GPU
is available, TensorFlow will use it automatically.

---

## 3. Reproducing the results

```bash
# 1. Launch Jupyter (the setup script also offers to do this directly).
jupyter notebook final_update_feder.ipynb

# 2. In the notebook: Kernel > Restart Kernel > Restart and Run All Cells.
#    The notebook auto-runs:
#      Phase 1   data prep + EDA               (cells 1-22)
#      Phase 2   PSO hyperparameter search     (cells 23-42)
#      Phase 2b  proposed CNN-Attn-GRU + ensemble (cells 44-46)
#      Phase 3   Heterogeneous FedAvg          (cell 47)
#      Step 8    SHAP explainability           (cell 48)
#      Step 9    Baseline comparison           (cell 49)
#      Step 10   Architectural ablation (V1-V4)(cell 51)
#      Step 11   Multi-seed robustness         (cell 52)
#      Step 12   DP-SGD privacy-utility sweep  (cell 53)

# 3. Populate manuscript with real numbers.
python _post_run_patch.py
```

The notebook writes the following artefacts to the project root:

| Path | Contents |
| --- | --- |
| `model_comparison.csv`         | R² / MAE / RMSE for all baselines + proposed + ensemble + FL |
| `fl_per_client_metrics.csv`    | Federated global model evaluated per client's test split |
| `fl_comms_cost.csv`            | Bytes uploaded per round (dense vs sparse), savings % |
| `ablation_results.csv`         | V1 (GRU) / V2 (CNN+GRU) / V3 (+Attn) / V4 (+PSO) with R², params, train time |
| `multiseed_results.csv`        | V4 across seeds {0,1,2}; paired t-test vs ensemble baseline |
| `dp_sgd_results.csv`           | (σ, ε, R², MAE, RMSE) per client for σ ∈ {0.5, 1.0, 2.0} |
| `shap_feature_ranking.csv`     | Mean(\|SHAP\|) ranking across RF / GB / proposed model |
| `shap_*.png`, `ablation_study.png`, `model_performance_comparison.png`, `dp_sgd_accuracy_vs_epsilon.png` | Figures referenced by the manuscript |
| `manuscript_v5_final.docx`     | Manuscript with all `<run>` and `<pending>` placeholders replaced |

### Two reproduction paths

Recipients have two choices after `setup.ps1` / `setup.sh` finishes:

**Path A — Trust the bundled reference results (~1 sec)**

The 7 result CSVs and 7 PNGs at the bundle root are the authors'
end-to-end run. To produce the filled manuscript without retraining:

```bash
python _post_run_patch.py     # writes manuscript_v5_final.docx
```

**Path B — Reproduce from scratch (~60–90 min on CPU)**

```bash
jupyter notebook final_update_feder.ipynb
# In Jupyter: Kernel > Restart Kernel > Restart and Run All Cells.
# All result CSVs and PNGs are overwritten with the fresh run's numbers.
python _post_run_patch.py     # writes manuscript_v5_final.docx with the new numbers
```

### Verification checklist (after a full re-run)

If you re-execute the notebook, two invariants must hold:

| Invariant | Why |
| --- | --- |
| `dp_sgd_results.csv` ε column is **identical** to the bundled reference (20.95, 3.35, 1.08 for Victoria at σ=0.5/1.0/2.0) | ε is deterministic in the recipe `(n_train, batch, σ, total_epochs, δ)` — independent of the trained model |
| `dp_sgd_results.csv` R²/MAE/RMSE columns **vary slightly** from the bundled reference (±0.05–0.15 in R²) | DP-SGD injects fresh Gaussian noise on every gradient step; this is the defining property that makes the privacy guarantee work |

If both hold → the cell is correct in both modes.
If ε drifts → the privacy accountant has a bug; re-check the `[accountant]
using: …` line printed at the top of cell 53.

### Runtime expectations

| Stage | CPU (typical laptop) | GPU (RTX 3090) |
| --- | --- | --- |
| Data prep + EDA | < 1 min | < 1 min |
| PSO search (24-day tutorial; optional, can skip cells 23–42) | ~10 min | ~3 min |
| Phase 2b + Heterogeneous FL (10 rounds × 3 clients) | ~15 min | ~5 min |
| 5 baselines (ARIMA + ANN + LSTM + BiLSTM + GRU) | ~15 min | ~5 min |
| Ablation V1–V4 | ~15 min | ~4 min |
| Multi-seed (3 runs of V4) | ~10 min | ~3 min |
| DP-SGD sweep (3 σ × 5 rounds × 3 clients) | ~15 min | ~5 min |
| **Total end-to-end** | **~60–90 min** | **~25–35 min** |

---

## 4. Configuration

Most knobs are inline near the top of each cell; the principal ones:

| Cell | Variable | Default | Purpose |
| --- | --- | --- | --- |
| 46 | `SEQ_LEN_ADV` | 48 | Lookback window (days) used by all sequential models |
| 47 | `N_ROUNDS` | 10 | Federated communication rounds |
| 47 | `LOCAL_EPOCHS` | 3 | Local epochs per client per round |
| 47 | `PRUNING_RATIO` | 0.10 | Per-tensor magnitude percentile zeroed before upload |
| 30 | `n_particles`, `iters` | 8, 10 | PSO budget |
| 51 | `EPOCHS`, `PATIENCE` | 50, 8 | Ablation training budget |
| 52 | `SEEDS` | [0,1,2] | Multi-seed list |
| 53 | `SIGMAS` | [0.5, 1.0, 2.0] | DP-SGD noise multipliers |
| 53 | `L2_CLIP` | 1.0 | DP-SGD per-microbatch gradient clipping norm |
| 53 | `DELTA` | 1e-5 | DP-SGD privacy parameter δ |

---

## 5. Ablations

Cell 51 ships four architectural variants that share data, split, scaler, and
training budget so MAE/RMSE/R² are directly comparable:

| Variant | Description |
| --- | --- |
| **V1** | Two-layer GRU only (no CNN, no Attention) |
| **V2** | 3× Conv1D → GRU stack (no Attention) |
| **V3** | 3× Conv1D → 2× Multi-Head Attention → 2× GRU (default hyperparams) |
| **V4** | V3 with PSO-selected hyperparameters (the proposed model) |

Cell 53 sweeps the DP-SGD noise multiplier σ ∈ {0.5, 1.0, 2.0} to trace the
privacy-utility frontier. Cell 47 reports both with-pruning and dense FedAvg
communication cost in `fl_comms_cost.csv`.

Additional ablations the framework supports (one-line edits in the notebook):

- **No pruning**: set `PRUNING_RATIO = 0.0` in cell 47.
- **No FL (centralised baseline)**: cell 46 already trains the proposed model
  on Victoria-only; that is the centralised number used in Table 5.
- **Different lookback**: change `SEQ_LEN_ADV` in cell 46 and re-run from
  cell 46 onward.

---

## 6. Replication on a second dataset

The framework is dataset-agnostic at the daily resolution. To add a fourth
federated client:

1. Provide a daily-resolution CSV with at minimum a `date` column and a
   `demand` (or rename-to-`demand`) numeric column. Weather / calendar
   columns are optional; missing ones are imputed as zero or NaN.
2. Add a loader to `dataset_alignment.py` following the `load_victoria` /
   `load_household` / `load_panama` pattern; ensure it returns a DataFrame
   with the `UNIFIED_COLS` schema.
3. Add the new dataset to `RAW_PATHS` and `ALIGNED_PATHS`, then call
   `align_all(overwrite=True)`.
4. Add a fourth entry to the `("Victoria", "Household", "Panama")` tuple in
   cell 47 and re-run from cell 47.

Sub-daily resolutions (hourly, 15-minute) require a deeper rewrite of
`engineer_unified_features` and the sequence-window construction.

---

## 7. Citation

```bibtex
@article{safegrid2026,
  title  = {Federated Explainable Data Engineering Framework for Multi-Domain
            AI: Integrating Time-Series, Graph and Risk-Aware Learning
            Pipelines},
  author = {Anonymous},
  year   = {2026},
}
```

(Authorship and bibliographic details to be filled in after peer review.)

---

## 8. License

Code released under the Apache License 2.0. The three smart-grid datasets
are governed by their respective licenses:

- **Victoria (AU) Electricity Demand**: redistributed under the original
  Kaggle dataset license (re-check on Kaggle before publication).
- **UCI Household Electric Power Consumption**: public-research use under
  the UCI Machine Learning Repository terms.
- **Panama STLF**: redistribute via Mendeley DOI or Kaggle dataset link, not
  the raw CSV.
