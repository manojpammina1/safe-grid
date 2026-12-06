param([switch]$Install)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$monitorPolicy = Get-Content -LiteralPath (Join-Path $repo 'configs/monitor_v2.json') -Raw | ConvertFrom-Json
if ($Install -and -not $monitorPolicy.monitoring_enabled) {
    throw 'Monitoring is stopped by the user; do not install or enable schedules until explicit authorization to resume.'
}
$python = Join-Path $repo '.venv/Scripts/python.exe'
$definitions = @(
    @{Name='SAFEGRID_V2_Collector'; Command='collect'; Minutes=60},
    @{Name='SAFEGRID_V2_Dispatcher'; Command='dispatch'; Minutes=5}
)
foreach ($definition in $definitions) {
    $action = New-ScheduledTaskAction -Execute $python -Argument "-m safegrid.monitor.cli $($definition.Command)" -WorkingDirectory $repo
    $trigger = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(2)) -RepetitionInterval (New-TimeSpan -Minutes $definition.Minutes)
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 50)
    $principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $task = New-ScheduledTask -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'SAFE-GRID V2 engineering shadow monitoring; not a confirmatory research holdout. No grid control.'
    if ($Install) {
        if (Get-ScheduledTask -TaskName $definition.Name -ErrorAction SilentlyContinue) {
            Write-Output "$($definition.Name) already exists; preserved."
        } else {
            Register-ScheduledTask -TaskName $definition.Name -InputObject $task | Select-Object TaskName,State
        }
    } else {
        Write-Output "$($definition.Name): every $($definition.Minutes) minutes. Use -Install to register."
    }
}
Write-Output 'BA-local dispatcher: 23:40 through 23:50; hard cutoff 23:55. DST-aware. Sleeping or logged-off workstation can miss runs; no backdating.'
