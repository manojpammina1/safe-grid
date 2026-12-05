param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("install", "test", "reproduce", "multiseed", "build-data", "autonomous", "connections", "env-check", "lint", "phase2-local", "check-cuda", "phase2-eval", "phase2-complete", "rolling-cv", "week8-complete", "fl-smoke", "fl", "fl-all", "fl-compare", "phase3-complete", "dp-smoke", "dp-sweep", "phase4-complete", "compression-smoke", "compression-sweep", "phase5-complete", "phase6-complete", "phase7-complete", "demo-export", "demo", "tune-fl")]
    [string]$Target,
    [string]$Python = "",
    [int]$Seed = 0,
    [string]$DataConfig = "sample_1mo"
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
    "build-data" {
        & $Python scripts/build_data.py --config-name $DataConfig
    }
    "autonomous" {
        & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "scripts\autonomous_pipeline.ps1")
    }
    "connections" {
        & $Python scripts/check_connections.py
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
    "phase2-local" {
        $env:WANDB_MODE = "disabled"
        & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "scripts\run_phase2_local.ps1")
    }
    "check-cuda" {
        & $Python scripts/check_cuda.py
    }
    "phase2-eval" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_phase2_eval.py
    }
    "phase2-complete" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_phase2_complete.py
    }
    "rolling-cv" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_rolling_cv.py
    }
    "week8-complete" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_week8.py --decision-only --skip-nhits --skip-chronos
    }
    "fl-smoke" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_fl.py --config-name eia930_fl_mlp_smoke
    }
    "fl" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_fl.py --config-name eia930_fl_mlp_fedavg
    }
    "fl-all" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_fl.py --config-name eia930_fl_mlp_fedprox
        & $Python scripts/run_fl.py --config-name eia930_fl_mlp_fedadam
        & $Python scripts/run_fl.py --config-name eia930_fl_mlp_ditto
        & $Python scripts/run_fl.py --config-name eia930_fl_mlp_fedavg_half
    }
    "fl-compare" {
        & $Python scripts/compare_fl_baselines.py
    }
    "phase3-complete" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_phase3_complete.py
    }
    "dp-smoke" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_dp_sweep.py --config-name eia930_dp_fedavg_smoke
    }
    "dp-sweep" {
        $env:WANDB_MODE = "disabled"
        $env:CUDA_VISIBLE_DEVICES = ""
        & $Python scripts/run_dp_sweep_all.py
    }
    "phase4-complete" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_phase4_complete.py
    }
    "compression-smoke" {
        $env:WANDB_MODE = "disabled"
        $env:CUDA_VISIBLE_DEVICES = ""
        & $Python scripts/run_compression_sweep.py --config-name eia930_fl_compression_smoke
    }
    "compression-sweep" {
        $env:WANDB_MODE = "disabled"
        $env:CUDA_VISIBLE_DEVICES = ""
        & $Python scripts/run_compression_sweep_all.py
    }
    "phase5-complete" {
        $env:WANDB_MODE = "disabled"
        $env:CUDA_VISIBLE_DEVICES = ""
        & $Python scripts/run_phase5_complete.py
    }
    "phase6-complete" {
        $env:WANDB_MODE = "disabled"
        & $Python scripts/run_phase6_complete.py
    }
    "phase7-complete" {
        & $Python scripts/build_paper.py
        & $Python scripts/build_commercialization_demo.py
    }
    "demo-export" {
        & $Python scripts/export_demo_data.py
    }
    "demo" {
        & $Python scripts/export_demo_data.py
        & $Python -m streamlit run (Join-Path $PSScriptRoot "demo\app.py")
    }
    "tune-fl" {
        $env:WANDB_MODE = "disabled"
        $env:CUDA_VISIBLE_DEVICES = ""
        & $Python scripts/tune_fl_hparams.py
    }
}
