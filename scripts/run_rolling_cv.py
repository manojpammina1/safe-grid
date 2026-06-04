"""Rolling-origin 6-fold CV on EIA featured data (Phase 2)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from safegrid.config.logging_config import get_logger, setup_logging
from safegrid.config.run_manifest import ManifestRecorder, RunManifest
from safegrid.evaluation.rolling_cv import run_rolling_cv_suite

logger = get_logger("scripts.run_rolling_cv")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.environ.setdefault("LOG_TO_FILE", "1")
    os.environ.setdefault("WANDB_MODE", "disabled")
    setup_logging(level="INFO", log_dir=root / "logs", run_name="eia930_rolling_cv")

    from scripts.run_experiment import _model_factory

    featured = root / "data/processed/eia930_featured.parquet"
    if not featured.exists():
        logger.error("Missing %s", featured)
        return 1

    import pandas as pd

    df = pd.read_parquet(featured)
    out_dir = root / "outputs/eia930_rolling_cv"
    factories = {
        "naive": lambda s: _model_factory("seasonal_naive_168", seed=s)(),
        "day_ahead": lambda s: _model_factory("eia_day_ahead", seed=s)(),
        "lightgbm": lambda s: _model_factory("lightgbm_quantile", seed=s)(),
    }

    manifest = RunManifest(
        experiment_name="eia930_rolling_cv",
        model="naive+day_ahead+lightgbm",
        output_dir=str(out_dir),
    )
    with ManifestRecorder(manifest, out_dir):
        t0 = time.perf_counter()
        summary = run_rolling_cv_suite(
            df,
            factories,
            out_dir,
            n_folds=6,
            test_days=30,
            val_days=14,
            seed=0,
            cv_start="2023-01-01",
        )
        manifest.add_step("rolling_cv", time.perf_counter() - t0)
        manifest.metrics = {k: v["pooled"] for k, v in summary.items()}

    logger.info("Rolling CV pooled MAE: %s", {k: v["pooled"]["mae"] for k, v in summary.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
