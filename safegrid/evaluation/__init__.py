"""Evaluation package."""

from safegrid.evaluation.conformal import SplitConformalPredictor
from safegrid.evaluation.cv import CVFold, rolling_origin_cv
from safegrid.evaluation.metrics import (
    compute_all_point_metrics,
    coverage,
    crps_empirical,
    mae,
    peak_mae,
    pinball_loss,
    pinball_loss_multi,
    r2_score,
    rmse,
    top100_mape,
)
from safegrid.evaluation.multiseed import (
    MultiSeedResult,
    aggregate_metrics,
    run_multiseed_experiment,
)
from safegrid.evaluation.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    diebold_mariano,
    mean_std_across_seeds,
    stationary_bootstrap,
    wilcoxon_signed_rank,
)

__all__ = [
    "SplitConformalPredictor",
    "CVFold",
    "rolling_origin_cv",
    "MultiSeedResult",
    "aggregate_metrics",
    "run_multiseed_experiment",
    "compute_all_point_metrics",
    "coverage",
    "crps_empirical",
    "mae",
    "peak_mae",
    "pinball_loss",
    "pinball_loss_multi",
    "r2_score",
    "rmse",
    "top100_mape",
    "benjamini_hochberg",
    "bootstrap_ci",
    "diebold_mariano",
    "mean_std_across_seeds",
    "stationary_bootstrap",
    "wilcoxon_signed_rank",
]
