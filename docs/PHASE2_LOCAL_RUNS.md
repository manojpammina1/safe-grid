# Phase 2 — local runs (CPU + optional GPU)

## Hardware notes

| Workload | Device | Typical local time |
|----------|--------|-------------------|
| LightGBM (`eia930_lightgbm`) | **CPU** (`n_jobs=-1`) | **3–8 min** (1 seed) |
| LightGBM multiseed (5 seeds) | CPU | **15–40 min** |
| Naive / day-ahead | CPU | **< 1 min** each |
| TFT / N-HiTS (later) | **GPU** | hours (after compute sign-off) |

LightGBM does not use your GPU by default. The internal GPU is for deep baselines in a later step.

## Logging (progress + effort)

Each experiment writes:

1. **Console + file log:** `logs/<run_name>_YYYYMMDD_HHMMSS.log`
2. **Run manifest:** `outputs/<experiment>/run_manifest.json` (timings, CPU/GPU info, row counts)
3. **Metrics:** `outputs/<experiment>/metrics_seed*.json` or `metrics_multiseed.json`

Phase 2 orchestration also writes `logs/phase2_local_*.log`.

Enable manually:

```powershell
$env:LOG_TO_FILE = "1"
$env:LOG_LEVEL = "INFO"
```

Or rely on `eia930_featured_base` config (`logging.to_file: true`).

## Commands

```powershell
# All Phase 2 LightGBM runs (recommended)
.\scripts\run_phase2_local.ps1

# Or individually
python scripts/run_experiment.py --config-name eia930_lightgbm
python scripts/run_experiment.py --config-name eia930_lightgbm_multiseed
```

## Tail progress while running

```powershell
Get-Content logs\eia930_lightgbm_*.log -Wait -Tail 20
Get-Content logs\phase2_local_*.log -Wait -Tail 15
```

## CUDA in this project (.venv)

CUDA is **system-wide** (driver OK on RTX 2080 SUPER) but **PyTorch was not in `.venv`** initially.

```powershell
# One-time install (~2.5 GB download)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\make.ps1 check-cuda
```

## Phase 2 evaluation (per-BA + DM+HLN)

```powershell
.\make.ps1 phase2-eval
# Output: outputs/eia930_baseline_comparison/baseline_comparison.json
```

Est. **~1–2 min** CPU (re-fits LightGBM once).

## After run

```powershell
Get-Content outputs\eia930_lightgbm\run_manifest.json
Get-Content outputs\eia930_lightgbm_multiseed\metrics_multiseed.json
Get-Content outputs\eia930_baseline_comparison\baseline_comparison.json
```
