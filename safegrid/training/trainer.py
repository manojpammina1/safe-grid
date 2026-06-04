"""Minimal experiment trainer for Phase 0 smoke tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger
from safegrid.evaluation.conformal import SplitConformalPredictor
from safegrid.evaluation.metrics import compute_all_point_metrics, coverage, pinball_loss_multi
from safegrid.models.base import BaseForecaster
from safegrid.training.seeds import set_seed
from safegrid.training.tracking import wandb_run

logger = get_logger("training.trainer")


@dataclass
class TrainResult:
    metrics: dict[str, float] = field(default_factory=dict)
    conformal_coverage: float | None = None
    seed: int = 0


def run_single_experiment(
    model: BaseForecaster,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "demand",
    feature_cols: list[str] | None = None,
    seed: int = 0,
    quantiles: list[float] | None = None,
    wandb_project: str = "safegrid",
    wandb_enabled: bool = True,
) -> TrainResult:
    set_seed(seed)
    quantiles = quantiles or [0.1, 0.5, 0.9]
    logger.info(
        "Training %s seed=%s (train=%s val=%s test=%s rows)",
        model.name,
        seed,
        len(train_df),
        len(val_df),
        len(test_df),
    )

    if feature_cols is None:
        feature_cols = [c for c in train_df.columns if c not in (target_col, "timestamp", "ba_id")]

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = compute_all_point_metrics(y_test.to_numpy(), y_pred)

    q_preds = model.predict_quantiles(X_test, quantiles)
    q_matrix = np.column_stack([q_preds[q] for q in quantiles])
    metrics["pinball"] = pinball_loss_multi(y_test.to_numpy(), q_matrix, quantiles)

    conformal = SplitConformalPredictor(alpha=0.10)
    y_val_pred = model.predict(X_val)
    conformal.fit(y_val.to_numpy(), y_val_pred)
    lower, upper = conformal.predict_interval(y_pred)
    cov = coverage(y_test.to_numpy(), lower, upper)

    with wandb_run(
        wandb_project,
        name=f"{model.name}_seed{seed}",
        config={"seed": seed},
        enabled=wandb_enabled,
    ) as run:
        run.log({**metrics, "conformal_coverage": cov})

    logger.info(
        "%s seed=%s: mae=%.2f rmse=%.2f r2=%.3f coverage=%.3f",
        model.name,
        seed,
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
        cov,
    )
    return TrainResult(metrics=metrics, conformal_coverage=cov, seed=seed)
