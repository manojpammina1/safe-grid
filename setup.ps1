# Safe-Grid v2 setup (Windows)
#
#   .\setup.ps1                                   # install v2 package + register kernel
#   .\setup.ps1 -Python "C:\path\to\python.exe"   # override interpreter
#   .\setup.ps1 -Legacy                           # also install v1 notebook deps (TensorFlow)
#
# After setup:
#   copy .env.example .env   # fill in API keys locally
#   .\make.ps1 test
#   .\make.ps1 reproduce -Seed 0

param(
    [string]$Python = "",
    [switch]$Legacy
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = Join-Path $root ".venv"

function Find-Python311 {
    $candidates = @(
        "$env:USERPROFILE\.pyenv\pyenv-win\versions\3.11.9\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python311\python.exe",
        "$env:ProgramFiles\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    try {
        $p = (& py -3.11 -c "import sys; print(sys.executable)" 2>$null)
        if ($p -and (Test-Path $p.Trim())) { return $p.Trim() }
    } catch {}
    return $null
}

if (-not $Python) { $Python = Find-Python311 }
if (-not $Python -or -not (Test-Path $Python)) {
    Write-Host "ERROR: Python 3.11 not found." -ForegroundColor Red
    exit 1
}

Write-Host "Python: $Python ($(& $Python --version 2>&1))" -ForegroundColor Cyan

if (-not (Test-Path $venv)) {
    Write-Host "Creating venv at $venv ..."
    & $Python -m venv $venv
}

$venvPy = Join-Path $venv "Scripts\python.exe"
& $venvPy -m pip install --upgrade pip setuptools wheel

Write-Host "Installing Safe-Grid v2 package [dev,tracking] ..."
& $venvPy -m pip install -e ".[dev,tracking]"

if ($Legacy) {
    Write-Host "Installing v1 notebook dependencies (TensorFlow) ..."
    & $venvPy -m pip install "tensorflow>=2.15,<2.17" "tensorflow-privacy>=0.9" pyswarms shap python-docx
}

Write-Host "Registering Jupyter kernel Safe-Grid (.venv) ..."
& $venvPy -m pip install ipykernel -q
& $venvPy -m ipykernel install --user --name safe-grid --display-name "Safe-Grid (.venv)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Note: Jupyter kernel not registered (optional for v2 CLI workflow)." -ForegroundColor DarkGray
}

$envFile = Join-Path $root ".env"
$envExample = Join-Path $root ".env.example"
if (-not (Test-Path $envFile)) {
    Copy-Item $envExample $envFile
    Write-Host "Created .env from .env.example - fill in your API keys." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host '  .\.venv\Scripts\Activate.ps1'
Write-Host '  .\make.ps1 test'
Write-Host '  .\make.ps1 reproduce -Seed 0'
Write-Host '  .\make.ps1 multiseed'
