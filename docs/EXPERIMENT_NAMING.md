# Experiment and config naming

Use one identifier everywhere: **Hydra `--config-name`** = `experiment.name` = `logging.run_name` = `outputs/<name>/`.

## Pattern

```
{scope}_{dataset}_{model}[_{multiseed}]
```

| Part | Examples |
|------|----------|
| **scope** | `phase0` (CI/smoke), `eia930` (real featured data) |
| **dataset** | `sample_1mo`, `featured` (implicit in eia930_* experiments) |
| **model** | `naive` (seasonal 168h), `day_ahead`, `lightgbm` |
| **multiseed** | suffix `_multiseed` when `experiment.seeds` is set |

## Phase 0 (synthetic)

| Config | Model | Output |
|--------|-------|--------|
| `phase0_sample_1mo_reproduce` | `seasonal_naive_168` | `outputs/phase0_sample_1mo_reproduce/` |
| `phase0_sample_1mo_multiseed` | `seasonal_naive_168` | `outputs/phase0_sample_1mo_multiseed/` |

Aliases (deprecated names): `reproduce` → `phase0_sample_1mo_reproduce`, `multiseed_smoke` → `phase0_sample_1mo_multiseed`.

## Phase 2 (EIA-930 featured)

| Config | `experiment.model` | Output |
|--------|-------------------|--------|
| `eia930_naive` | `seasonal_naive_168` | `outputs/eia930_naive/` |
| `eia930_naive_multiseed` | `seasonal_naive_168` | `outputs/eia930_naive_multiseed/` |
| `eia930_day_ahead` | `eia_day_ahead` | `outputs/eia930_day_ahead/` |
| `eia930_day_ahead_multiseed` | `eia_day_ahead` | `outputs/eia930_day_ahead_multiseed/` |
| `eia930_lightgbm` | `lightgbm_quantile` | `outputs/eia930_lightgbm/` |
| `eia930_lightgbm_multiseed` | `lightgbm_quantile` | `outputs/eia930_lightgbm_multiseed/` |

## Phase 3 (FL — FedResidualMLP)

| Config | `fl.strategy` | Output |
|--------|---------------|--------|
| `eia930_fl_mlp_smoke` | `fedavg` (2 BAs, sample_1mo) | `outputs/eia930_fl_mlp_smoke/` |
| `eia930_fl_mlp_fedavg` | `fedavg` | `outputs/eia930_fl_mlp_fedavg/` |
| `eia930_fl_mlp_fedprox` | `fedprox` | `outputs/eia930_fl_mlp_fedprox/` |
| `eia930_fl_mlp_fedadam` | `fedadam` | `outputs/eia930_fl_mlp_fedadam/` |
| `eia930_fl_mlp_ditto` | `ditto` | `outputs/eia930_fl_mlp_ditto/` |
| `eia930_fl_mlp_fedavg_half` | `fedavg` (50% clients) | `outputs/eia930_fl_mlp_fedavg_half/` |
| `eia930_fl_mlp_fedavg_multiseed` | `fedavg` × 5 seeds | `outputs/eia930_fl_mlp_fedavg_multiseed/` |

Comparison table: `outputs/eia930_fl_comparison/` via `.\make.ps1 fl-compare` or `phase3-complete`.

Shared data/splits: `eia930_featured_base.yaml` (not run directly).

## Data builds (separate from experiments)

| Config | Artifact |
|--------|----------|
| `eia930_v1` | `data/processed/eia930_v1.parquet` |
| `eia930_smoke` | `data/processed/eia930_smoke.parquet` |
| `eia930_featured` | `data/processed/eia930_featured.parquet` |
| `eia930_featured_smoke` | `data/processed/eia930_featured_smoke.parquet` |
| `sample_1mo` | `data/processed/sample_1mo.parquet` |

## Examples

```powershell
.\make.ps1 reproduce -Seed 0
python scripts/run_experiment.py --config-name eia930_day_ahead
python scripts/run_experiment.py --config-name eia930_lightgbm_multiseed
```

Do not use vague names like `*_smoke` on full EIA experiments; reserve `*_smoke` for **small data configs** only (`eia930_smoke`, `eia930_featured_smoke`).
