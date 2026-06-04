"""Phase 2 evaluation: per-BA metrics + DM+HLN across baselines (~2–3 min CPU)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from safegrid.config.logging_config import setup_logging, get_logger, log_step
from safegrid.config.run_manifest import ManifestRecorder, RunManifest, write_manifest
from safegrid.evaluation.baseline_report import run_baseline_comparison

logger = get_logger("scripts.run_phase2_eval")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    import os

    os.environ.setdefault("LOG_TO_FILE", "1")
    setup_logging(level="INFO", log_dir=root / "logs", run_name="phase2_baseline_eval")
    sys.path.insert(0, str(root))

    from scripts.run_experiment import _model_factory

    featured = root / "data/processed/eia930_featured.parquet"
    if not featured.exists():
        logger.error("Missing %s — run: make.ps1 build-data -DataConfig eia930_featured", featured)
        return 1

    out_dir = root / "outputs/eia930_baseline_comparison"
    manifest = RunManifest(
        experiment_name="eia930_baseline_comparison",
        model="naive+day_ahead+lightgbm",
        output_dir=str(out_dir),
    )

    with ManifestRecorder(manifest, out_dir):
        t0 = time.perf_counter()
        with log_step(logger, "baseline_comparison"):
            report = run_baseline_comparison(
                featured,
                out_dir,
                _model_factory,
                seed=0,
            )
        manifest.add_step("baseline_comparison", time.perf_counter() - t0)
        manifest.metrics = report["pooled_test"]
        manifest.data = {"dm_tests": report["dm_hln_absolute_h24"]}

    logger.info("Pooled MAE: %s", report["pooled_test"])
    logger.info("DM+HLN (h=24): %s", report["dm_hln_absolute_h24"])
    logger.info("BH-FDR: %s", report.get("benjamini_hochberg_0.05"))
    logger.info("Horizons: %s", report.get("horizons"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
