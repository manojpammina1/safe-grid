"""Direct horizon evaluation (h+1, h+24) per locked protocol."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from safegrid.evaluation.metrics import mae, rmse

HORIZONS = (1, 24)


def add_horizon_target(
    df: pd.DataFrame,
    horizon: int,
    target_col: str = "demand",
    out_col: str | None = None,
    group_col: str = "ba_id",
) -> pd.DataFrame:
    """Align features at t with target demand at t+horizon."""
    out = df.sort_values([group_col, "timestamp"]).copy()
    col = out_col or f"target_h{horizon}"
    out[col] = out.groupby(group_col)[target_col].shift(-horizon)
    return out.dropna(subset=[col]).reset_index(drop=True)


def persistence_horizon_metrics(
    test_df: pd.DataFrame,
    horizon: int,
    pred_col: str = "demand",
    target_col: str = "demand",
) -> dict[str, Any]:
    """Fast horizon metrics using a fixed lag column (no refit)."""
    te = add_horizon_target(test_df, horizon, target_col)
    target_name = f"target_h{horizon}"
    if pred_col not in te.columns:
        pred_col = "demand"
    y_true = te[target_name].to_numpy()
    y_pred = te[pred_col].to_numpy(dtype=float)
    return {
        "horizon": horizon,
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "n": len(te),
        "predictor": pred_col,
    }


def evaluate_horizon(
    model_factory,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon: int,
    *,
    seed: int = 0,
    target_col: str = "demand",
) -> dict[str, Any]:
    """Fit on horizon-shifted target; score on test."""
    from safegrid.training.seeds import set_seed

    set_seed(seed)
    target_name = f"target_h{horizon}"

    tr = add_horizon_target(train_df, horizon, target_col, target_name)
    va = add_horizon_target(val_df, horizon, target_col, target_name)
    te = add_horizon_target(test_df, horizon, target_col, target_name)

    feats = [c for c in tr.columns if c not in (target_name, target_col, "timestamp", "ba_id")]

    model = model_factory()
    if hasattr(model, "fit_frame"):
        model.fit_frame(tr, target_col=target_name)
        y_pred = model.predict_frame(te, target_col=target_name)
    else:
        model.fit(tr[feats], tr[target_name])
        y_pred = model.predict(te[feats])
    y_true = te[target_name].to_numpy()

    return {
        "horizon": horizon,
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "n": len(te),
    }


def evaluate_horizons_for_model(
    model_factory,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = HORIZONS,
    seed: int = 0,
) -> dict[int, dict[str, Any]]:
    return {
        h: evaluate_horizon(model_factory, train_df, val_df, test_df, h, seed=seed)
        for h in horizons
    }
