param(
    [ValidateSet('Dashboard','Collect','Dispatch','Preview','Audit','Export','Train','Status')]
    [string]$Action = 'Dashboard',
    [string]$BA = 'DUK',
    [string]$Target = ''
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv/Scripts/python.exe'
Set-Location -LiteralPath $repo
$monitorPolicy = Get-Content -LiteralPath (Join-Path $repo 'configs/monitor_v2.json') -Raw | ConvertFrom-Json
if ($Action -in @('Dashboard','Collect','Dispatch','Preview','Train') -and -not $monitorPolicy.monitoring_enabled) {
    Write-Output 'SAFE-GRID is stopped pending your professor discussion. Explicit user authorization is required to resume.'
    return
}
if ($Action -eq 'Dashboard') {
    & $python -m streamlit run (Join-Path $repo 'safegrid/monitor/app.py') --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false --client.toolbarMode viewer
} elseif ($Action -eq 'Status') {
    Get-ScheduledTask -TaskName 'SAFEGRID_V2_*' -ErrorAction SilentlyContinue | Select-Object TaskName,State
    & $python -m safegrid.monitor.cli audit
} else {
    $arguments = @('-m','safegrid.monitor.cli',$Action.ToLower())
    if ($Action -eq 'Preview') {
        $arguments += @('--ba',$BA)
        if ($Target) { $arguments += @('--target',$Target) }
    }
    if ($Action -eq 'Export') {
        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $arguments += @('--output',(Join-Path $repo "outputs/SAFE_GRID_Monitor_V2_Evidence_$stamp.zip"))
    }
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Monitor operation reported failure ($LASTEXITCODE); check the evidence ledger." }
}
