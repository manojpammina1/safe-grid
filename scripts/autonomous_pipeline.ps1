# Autonomous Safe-Grid pipeline (run while away)
# Usage: .\scripts\autonomous_pipeline.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir ("autonomous_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))

function Log($msg) {
    $line = "{0} | {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

$env:WANDB_MODE = "disabled"

Log "=== Safe-Grid autonomous pipeline started ==="

Log "[1/5] pytest"
& $Py -m pytest -q 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "pytest.log")
if ($LASTEXITCODE -ne 0) { Log "pytest FAILED"; exit 1 }
Log "pytest OK"

Log "[2/5] EIA-930 v1 bulk build (20 BAs, 2022-2024)"
& $Py scripts/build_data.py --config-name eia930_v1 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eia930_v1.log")
if ($LASTEXITCODE -ne 0) { Log "eia930_v1 FAILED"; exit 1 }
Log "eia930_v1 OK"

Log "[3/5] EIA-930 featured build (weather + features)"
& $Py scripts/build_data.py --config-name eia930_featured 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eia930_featured.log")
if ($LASTEXITCODE -ne 0) { Log "eia930_featured FAILED"; exit 1 }
Log "eia930_featured OK"

Log "[4/5] Naive baseline on EIA data (seasonal naive)"
& $Py scripts/run_experiment.py --config-name eia930_naive 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eia930_naive.log")
if ($LASTEXITCODE -ne 0) { Log "eia930_naive FAILED"; exit 1 }
Log "eia930_naive OK"

Log "[5/5] EIA day-ahead baseline"
& $Py scripts/run_experiment.py --config-name eia930_naive experiment.model=eia_day_ahead output_dir=outputs/eia930_day_ahead 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eia930_day_ahead.log")
if ($LASTEXITCODE -ne 0) { Log "eia930_day_ahead FAILED"; exit 1 }
Log "eia930_day_ahead OK"

Log "=== Pipeline complete. Log: $LogFile ==="
