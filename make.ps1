param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("install", "test", "reproduce", "multiseed", "env-check", "lint")]
    [string]$Target,
    [string]$Python = "",
    [int]$Seed = 0
)

$ErrorActionPreference = "Stop"

if (-not $Python) {
    $venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) {
        $Python = $venvPy
    } else {
        $Python = "python"
    }
}

switch ($Target) {
    "install" {
        & $Python -m pip install -e ".[dev,tracking]"
    }
    "test" {
        $env:WANDB_MODE = "disabled"
        & $Python -m pytest tests/ -q
    }
    "reproduce" {
        $env:WANDB_MODE = "disabled"
        $env:SEED = $Seed
        & $Python scripts/reproduce.py
    }
    "multiseed" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/reproduce_multiseed.py
    }
    "env-check" {
        if (-not (Test-Path (Join-Path $PSScriptRoot ".env"))) {
            Write-Host "Copy .env.example to .env and fill in keys."
            exit 1
        }
        & $Python -c "from safegrid.config.env import load_dotenv, wandb_settings_safe; load_dotenv(); print(wandb_settings_safe())"
    }
    "lint" {
        & $Python -m ruff check safegrid tests scripts
    }
}
