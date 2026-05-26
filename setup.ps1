# One-click setup for Windows.
#
#   .\setup.ps1                                   # install + register kernel
#   .\setup.ps1 -Python "C:\path\to\python.exe"   # override interpreter
#
# Creates a .venv, installs requirements, and registers a Jupyter kernel
# named "Safe-Grid (.venv)" so VS Code / JupyterLab can run
# final_update_feder.ipynb against the same env.
#
# Re-running is safe: an existing .venv is reused; existing packages are
# upgraded if newer wheels exist.

param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = Join-Path $root ".venv"

function Find-Python311 {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python311\python.exe",
        "$env:ProgramFiles\Python311\python.exe",
        "$env:ProgramFiles(x86)\Python311\python.exe"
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

# ---------------------------------------------------------------------------
# 1. Locate a Python 3.11 interpreter
# ---------------------------------------------------------------------------
if (-not $Python) {
    $Python = Find-Python311
}
if (-not $Python -or -not (Test-Path $Python)) {
    Write-Host ""
    Write-Host "ERROR: Python 3.11 not found." -ForegroundColor Red
    Write-Host "Install it from https://www.python.org/downloads/release/python-3119/"
    Write-Host "or pass the path explicitly:" -ForegroundColor Yellow
    Write-Host "  .\setup.ps1 -Python C:\path\to\python.exe"
    exit 1
}

$ver = & $Python --version 2>&1
Write-Host "Python interpreter: $Python ($ver)" -ForegroundColor Cyan

if ($ver -notmatch "Python 3\.11") {
    Write-Host ""
    Write-Host "WARNING: Selected interpreter is not Python 3.11." -ForegroundColor Yellow
    Write-Host "TensorFlow and tensorflow-privacy may fail to install on other versions."
    Write-Host "Proceeding anyway."
}

# ---------------------------------------------------------------------------
# 2. Create / reuse .venv
# ---------------------------------------------------------------------------
if (-not (Test-Path $venv)) {
    Write-Host ""
    Write-Host "Creating venv at $venv ..." -ForegroundColor Cyan
    & $Python -m venv $venv
} else {
    Write-Host ""
    Write-Host "Reusing existing venv at $venv" -ForegroundColor Cyan
}

$venvPy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "ERROR: venv creation failed; $venvPy not found." -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# 3. Upgrade pip / setuptools / wheel
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Upgrading pip, setuptools, wheel ..." -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip setuptools wheel

# ---------------------------------------------------------------------------
# 4. Main requirements
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Installing main pipeline requirements ..." -ForegroundColor Cyan
Write-Host "(This pulls in TensorFlow + tensorflow-privacy and may take 5-10 minutes.)" -ForegroundColor DarkGray
& $venvPy -m pip install -r (Join-Path $root "requirements.txt")

# ---------------------------------------------------------------------------
# 5. Register Jupyter kernel
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Registering Jupyter kernel 'Safe-Grid (.venv)' ..." -ForegroundColor Cyan
& $venvPy -m ipykernel install --user --name safe-grid --display-name "Safe-Grid (.venv)" | Out-Null

# ---------------------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host " Setup complete." -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "Activate the venv:"
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "Launch the notebook:"
Write-Host "  jupyter notebook final_update_feder.ipynb" -ForegroundColor Yellow
Write-Host "  (or open it in VS Code / JupyterLab and pick the 'Safe-Grid (.venv)' kernel)"
Write-Host ""
Write-Host "Run all cells top-to-bottom (Kernel > Restart Kernel > Restart and Run All Cells)."
Write-Host "Total runtime ~60-90 minutes on CPU."
Write-Host ""
Write-Host "After the notebook finishes, populate the manuscript with real numbers:"
Write-Host "  python _post_run_patch.py" -ForegroundColor Yellow
Write-Host "  -> writes manuscript_v5_final.docx alongside manuscript_v4.docx"
Write-Host ""
Write-Host "Datasets:"
Write-Host "  Pre-aligned daily CSVs are bundled at data\aligned\."
Write-Host "  To regenerate them from raw sources, fetch the three CSVs into"
Write-Host "  data\raw\ (see project README) and call:"
Write-Host "    python -c ""from dataset_alignment import align_all; align_all(overwrite=True)"""
