"""Minimal experiment trainer for Phase 0 smoke tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import time

from safegrid.config.logging_config import format_duration, get_logger, log_step
from safegrid.config.forecast_task import resolve_tabular_feature_cols
from safegrid.evaluation.conformal import SplitConformalPredictor
from safegrid.evaluation.metrics import compute_all_point_metrics, coverage, pinball_loss_multi
from safegrid.models.base import BaseForecaster
from safegrid.training.seeds import set_seed
from safegrid.training.tracking import wandb_run

logger = get_logger("training.trainer")

# Rolling day-ahead models re-fit per block; a second predict pass only duplicates work.
# Week 8 sign-off uses pooled MAE — pinball/coverage from point forecasts are sufficient.
_ROLLING_POINT_MODELS = frozenset({"nhits", "nhits_smoke", "chronos_zero_shot"})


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
        feature_cols = resolve_tabular_feature_cols(train_df.columns)

    y_train = train_df[target_col]
    y_val = val_df[target_col]
    y_test = test_df[target_col]
    uses_frame = hasattr(model, "fit_frame")

    fit_df = train_df
    if uses_frame and getattr(model, "fit_on_train_val", False):
        fit_df = pd.concat([train_df, val_df], ignore_index=True)
        logger.info("Fit context includes train+val (%s rows)", len(fit_df))

    t_fit = time.perf_counter()
    with log_step(logger, "fit", model=model.name, rows=len(fit_df)):
        if uses_frame:
            model.fit_frame(fit_df, target_col=target_col)
        else:
            model.fit(fit_df[feature_cols], fit_df[target_col])
    fit_sec = time.perf_counter() - t_fit

    t_pred = time.perf_counter()
    setattr(model, "_log_seed", seed)
    if model.name in _ROLLING_POINT_MODELS:
        logger.info(
            "predict_test seed=%s model=%s rows=%s (rolling day-ahead — BA progress in model log)",
            seed,
            model.name,
            len(test_df),
        )
    with log_step(logger, "predict_test", model=model.name, seed=seed, rows=len(test_df)):
        if uses_frame:
            if hasattr(model, "set_rollout_context"):
                model.set_rollout_context(fit_df)
            y_pred = model.predict_frame(test_df, target_col=target_col)
        else:
            y_pred = model.predict(test_df[feature_cols])
    predict_sec = time.perf_counter() - t_pred
    logger.info(
        "predict_test seed=%s model=%s finished in %s",
        seed,
        model.name,
        format_duration(predict_sec),
    )

    metrics = compute_all_point_metrics(y_test.to_numpy(), y_pred)
    metrics["fit_sec"] = round(fit_sec, 3)
    metrics["predict_sec"] = round(predict_sec, 3)

    t_q = time.perf_counter()
    with log_step(logger, "predict_quantiles", n_quantiles=len(quantiles)):
        if model.name in _ROLLING_POINT_MODELS:
            q_preds = {q: y_pred.copy() for q in quantiles}
        else:
            q_input = test_df if uses_frame else test_df[feature_cols]
            q_preds = model.predict_quantiles(q_input, quantiles, target_col=target_col)
    metrics["quantile_predict_sec"] = round(time.perf_counter() - t_q, 3)
    q_matrix = np.column_stack([q_preds[q] for q in quantiles])
    metrics["pinball"] = pinball_loss_multi(y_test.to_numpy(), q_matrix, quantiles)

    cov: float | None
    if model.name in _ROLLING_POINT_MODELS:
        logger.info(
            "Skipping val conformal for %s (avoids extra rolling predict; MAE unchanged)",
            model.name,
        )
        cov = None
    else:
        conformal = SplitConformalPredictor(alpha=0.10)
        if uses_frame:
            if hasattr(model, "set_rollout_context"):
                model.set_rollout_context(fit_df)
            y_val_pred = model.predict_frame(val_df, target_col=target_col)
        else:
            y_val_pred = model.predict(val_df[feature_cols])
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

    cov_str = f"{cov:.3f}" if cov is not None else "n/a"
    logger.info(
        "%s seed=%s: mae=%.2f rmse=%.2f r2=%.3f coverage=%s",
        model.name,
        seed,
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
        cov_str,
    )
    return TrainResult(metrics=metrics, conformal_coverage=cov, seed=seed)
