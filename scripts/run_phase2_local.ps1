# Phase 2 local baseline runs with file logging + run manifests.
# Est. wall time (typical 8–16 core CPU, 252k train rows):
#   eia930_lightgbm          ~3–8 min
#   eia930_lightgbm_multiseed ~15–40 min
# GPU: LightGBM uses CPU (n_jobs=-1). GPU reserved for TFT/N-HiTS later.

param(
    [switch]$SkipLightgbmSingle,
    [switch]$SkipLightgbmMultiseed
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$MasterLog = Join-Path $Root "logs\phase2_local_$Stamp.log"
New-Item -ItemType Directory -Force -Path (Join-Path $Root "logs") | Out-Null

function Log([string]$Msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $Msg"
    Write-Host $line
    Add-Content -Path $MasterLog -Value $line
}

Log "Phase 2 local run started"
Log "Master log: $MasterLog"
Log "Per-experiment logs: logs/<run_name>_*.log"
Log "Manifests: outputs/<experiment>/run_manifest.json"

$env:LOG_TO_FILE = "1"
$env:LOG_LEVEL = "INFO"
$env:WANDB_MODE = "disabled"

if (-not $SkipLightgbmSingle) {
    Log "=== eia930_lightgbm (single seed) ==="
    $t0 = Get-Date
    & $Py scripts/run_experiment.py --config-name eia930_lightgbm 2>&1 | Tee-Object -FilePath (Join-Path $Root "logs\phase2_lightgbm_single_$Stamp.log")
    if ($LASTEXITCODE -ne 0) { Log "FAILED eia930_lightgbm"; exit 1 }
    Log "OK eia930_lightgbm ($(((Get-Date) - $t0).TotalMinutes.ToString('F1')) min)"
}

if (-not $SkipLightgbmMultiseed) {
    Log "=== eia930_lightgbm_multiseed (5 seeds) ==="
    $t0 = Get-Date
    & $Py scripts/run_experiment.py --config-name eia930_lightgbm_multiseed 2>&1 | Tee-Object -FilePath (Join-Path $Root "logs\phase2_lightgbm_multiseed_$Stamp.log")
    if ($LASTEXITCODE -ne 0) { Log "FAILED eia930_lightgbm_multiseed"; exit 1 }
    Log "OK eia930_lightgbm_multiseed ($(((Get-Date) - $t0).TotalMinutes.ToString('F1')) min)"
}

Log "=== CUDA check ==="
& $Py scripts/check_cuda.py 2>&1 | Tee-Object -FilePath (Join-Path $Root "logs\phase2_cuda_$Stamp.log")
if ($LASTEXITCODE -ne 0) {
    Log "CUDA not ready in .venv — deep GPU models deferred; CPU baselines continue"
} else {
    Log "CUDA OK in .venv"
}

Log "=== baseline comparison (per-BA + DM+HLN) ==="
$t0 = Get-Date
& $Py scripts/run_phase2_eval.py 2>&1 | Tee-Object -FilePath (Join-Path $Root "logs\phase2_eval_$Stamp.log")
if ($LASTEXITCODE -ne 0) { Log "FAILED phase2 eval"; exit 1 }
Log "OK baseline comparison ($(((Get-Date) - $t0).TotalMinutes.ToString('F1')) min)"

Log "Phase 2 local run complete"
Log "Review: outputs/eia930_lightgbm/run_manifest.json"
Log "Review: outputs/eia930_lightgbm_multiseed/run_manifest.json"
Log "Review: outputs/eia930_baseline_comparison/baseline_comparison.json"
