# Overnight Week 8 watchdog: monitor, restart on failure, finish decision + export.
param(
    [int]$PollSec = 600
)

$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Log = Join-Path $Root "logs\week8_overnight_watchdog.log"
$FairRunStart = Get-Date "2026-06-04 23:20:00"
$DoneMarker = Join-Path $Root "logs\week8_overnight_COMPLETE.txt"

function Write-Log([string]$Msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $Msg"
    Add-Content -Path $Log -Value $line
    Write-Host $line
}

function Get-JsonMae([string]$Path, [string]$Key = "metrics.mae") {
    if (-not (Test-Path $Path)) { return $null }
    try {
        $j = Get-Content $Path -Raw | ConvertFrom-Json
        if ($Key -eq "summary.mae.mean") { return [double]$j.summary.mae.mean }
        return [double]$j.metrics.mae
    } catch { return $null }
}

function Test-FairNhits {
    $f = Join-Path $Root "outputs\eia930_nhits_multiseed\metrics_multiseed.json"
    if (-not (Test-Path $f)) { return $false }
    if ((Get-Item $f).LastWriteTime -lt $FairRunStart) { return $false }
    $mae = Get-JsonMae $f "summary.mae.mean"
    # Fair run: fresh metrics file after protocol fix; exclude stale broken eval (~2853).
    return ($null -ne $mae -and $mae -lt 2500)
}

function Test-FairChronos {
    $f = Join-Path $Root "outputs\eia930_chronos\metrics_seed0.json"
    if (-not (Test-Path $f)) { return $false }
    if ((Get-Item $f).LastWriteTime -lt $FairRunStart) { return $false }
    $mae = Get-JsonMae $f "metrics.mae"
    # Fair run: fresh metrics after protocol fix (old stale eval ~5561).
    return ($null -ne $mae -and $mae -lt 25000)
}

function Get-Week8Procs {
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "run_week8|eia930_nhits|eia930_chronos|watch_week8" }
}

function Invoke-Step([string]$Name, [string[]]$CommandArgs) {
    Write-Log "START $Name"
    $env:WANDB_MODE = "disabled"
    $env:LOG_TO_FILE = "1"
    $proc = Start-Process -FilePath $Py -ArgumentList $CommandArgs -WorkingDirectory $Root -Wait -PassThru -NoNewWindow
    Write-Log "END $Name exit=$($proc.ExitCode)"
    return $proc.ExitCode
}

Write-Log "Watchdog started (poll=${PollSec}s, fair_run_after=$FairRunStart)"

if (Test-Path $DoneMarker) {
    Write-Log "Already complete: $DoneMarker"
    exit 0
}

while ($true) {
    if (Test-FairNhits -and (Test-FairChronos)) {
        $dec = Join-Path $Root "outputs\week8_decision\week8_decision.json"
        $needDecision = $true
        if (Test-Path $dec) {
            $j = Get-Content $dec -Raw | ConvertFrom-Json
            $nh = $j.appendix_models.nhits_multiseed.mae_mean
            if ($null -eq $nh) { $nh = $j.models.nhits_multiseed.mae_mean }
            if ($null -ne $nh -and [double]$nh -lt 2500) { $needDecision = $false }
        }
        if ($needDecision) {
            if (-not (Get-Week8Procs)) {
                Invoke-Step "week8_decision" @("scripts/run_week8.py", "--decision-only", "--skip-nhits", "--skip-chronos") | Out-Null
                Invoke-Step "export_results" @("scripts/export_results_for_review.py") | Out-Null
            }
        } else {
            Invoke-Step "export_results" @("scripts/export_results_for_review.py") | Out-Null
        }
        "completed_at=$(Get-Date -Format o)" | Set-Content $DoneMarker
        Write-Log "PIPELINE COMPLETE -> $DoneMarker"
        exit 0
    }

    $running = Get-Week8Procs
    if ($running) {
        $ids = ($running | ForEach-Object { $_.ProcessId }) -join ","
        Write-Log "Week8 job running (pids: $ids)"
    } else {
        if (-not (Test-FairNhits)) {
            Write-Log "N-HiTS not fair-complete; restarting multiseed"
            Invoke-Step "nhits_multiseed" @("scripts/run_experiment.py", "--config-name", "eia930_nhits_multiseed") | Out-Null
        } elseif (-not (Test-FairChronos)) {
            Write-Log "Chronos not fair-complete; starting chronos"
            Invoke-Step "chronos" @("scripts/run_experiment.py", "--config-name", "eia930_chronos") | Out-Null
        }
    }

    Start-Sleep -Seconds $PollSec
}
