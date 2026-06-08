"""Per-BA metrics, DM+HLN, bootstrap CI, and horizon evaluation (Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger, log_step
from safegrid.config.forecast_task import resolve_tabular_feature_cols
from safegrid.data.builder import chronological_splits
from safegrid.evaluation.horizons import (
    HORIZONS,
    evaluate_horizons_for_model,
    persistence_horizon_metrics,
)
from safegrid.evaluation.metrics import mae, rmse
from safegrid.evaluation.stats import benjamini_hochberg, bootstrap_ci, diebold_mariano
from safegrid.training.seeds import set_seed

logger = get_logger("evaluation.baseline_report")

PHASE2_MODELS = [
    ("seasonal_naive_168", "naive"),
    ("same_hour_yesterday", "same_hour_yesterday"),
    ("eia_day_ahead", "day_ahead"),
    ("lightgbm_quantile", "lightgbm"),
]

# Optional: ("per_ba_ets", "ets") — run via eia930_ets.yaml (experimental)


def predict_on_test(
    model_factory: Callable[[], Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    seed: int = 0,
    model_key: str,
) -> pd.DataFrame:
    """Fit model and return test rows with y_true / y_pred."""
    set_seed(seed)
    model = model_factory()
    target = "demand"
    fit_train = pd.concat([train_df, val_df], ignore_index=True)
    feature_cols = resolve_tabular_feature_cols(train_df.columns)

    if hasattr(model, "fit_frame"):
        ctx = fit_train if getattr(model, "fit_on_train_val", False) else train_df
        model.fit_frame(ctx, target_col=target)
    else:
        model.fit(train_df[feature_cols], train_df[target])

    if hasattr(model, "set_rollout_context"):
        model.set_rollout_context(fit_train)

    if hasattr(model, "predict_frame"):
        pred = model.predict_frame(test_df, target_col=target)
    else:
        pred = model.predict(test_df[feature_cols])
    out = test_df[["timestamp", "ba_id", target]].copy()
    out = out.rename(columns={target: "y_true"})
    out["y_pred"] = pred
    out["model"] = model_key
    out["seed"] = seed
    return out


def per_ba_metrics(pred_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ba, g in pred_df.groupby("ba_id"):
        yt = g["y_true"].to_numpy()
        yp = g["y_pred"].to_numpy()
        rows.append({"ba_id": ba, "n": len(g), "mae": mae(yt, yp), "rmse": rmse(yt, yp)})
    return pd.DataFrame(rows).sort_values("mae")


def dm_pair(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    h: int = 24,
) -> dict[str, float]:
    e_a = y_true - pred_a
    e_b = y_true - pred_b
    stat, p = diebold_mariano(e_a, e_b, h=h, loss="absolute")
    return {"dm_hln": stat, "p_value": p, "h": h}


def bootstrap_mae_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 200,
    max_errors: int = 50_000,
) -> dict[str, float]:
    errors = np.abs(y_true - y_pred)
    if len(errors) > max_errors:
        errors = np.random.default_rng(0).choice(errors, max_errors, replace=False)
    point, lo, hi = bootstrap_ci(errors, stat_fn=np.mean, n_bootstrap=n_bootstrap, rng=np.random.default_rng(0))
    return {"mae": point, "ci_lower": lo, "ci_upper": hi, "n_bootstrap": n_bootstrap}


def run_baseline_comparison(
    featured_path: Path,
    out_dir: Path,
    model_factory_for_name: Callable[[str, int], Callable[[], Any]],
    *,
    seed: int = 0,
    train_end: str = "2023-06-30",
    val_end: str = "2023-12-31",
    include_models: list[tuple[str, str]] | None = None,
    run_horizons: bool = True,
    run_bootstrap: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(featured_path)
    train, val, test = chronological_splits(df, train_end=train_end, val_end=val_end)
    logger.info("Baseline comparison: test=%s rows, %s BAs", len(test), test["ba_id"].nunique())

    models = include_models or PHASE2_MODELS
    pred_parts: list[pd.DataFrame] = []
    pooled: dict[str, dict[str, float]] = {}
    horizons_all: dict[str, Any] = {}
    bootstrap_all: dict[str, Any] = {}

    for model_name, key in models:
        with log_step(logger, "baseline_model", model=key):
            try:
                fit_train = pd.concat([train, val], ignore_index=True) if key == "ets" else train
                part = predict_on_test(
                    model_factory_for_name(model_name, seed),
                    fit_train,
                    val,
                    test,
                    seed=seed,
                    model_key=key,
                )
            except Exception as exc:
                logger.exception("Skipping model %s: %s", key, exc)
                continue
            pred_parts.append(part)
            yt = part["y_true"].to_numpy()
            yp = part["y_pred"].to_numpy()
            pooled[key] = {"mae": mae(yt, yp), "rmse": rmse(yt, yp), "n": len(part)}
            if run_bootstrap:
                bootstrap_all[key] = bootstrap_mae_ci(yt, yp)
            if run_horizons:
                if key in ("naive", "same_hour_yesterday", "day_ahead"):
                    pred_col = {
                        "naive": {1: "demand", 24: "demand_lag_168"},
                        "same_hour_yesterday": {1: "demand_lag_24", 24: "demand_lag_24"},
                        "day_ahead": {1: "demand_forecast", 24: "demand_forecast"},
                    }[key]
                    horizons_all[key] = {
                        h: persistence_horizon_metrics(test, h, pred_col=pred_col.get(h, "demand"))
                        for h in HORIZONS
                    }
                else:
                    horizons_all[key] = evaluate_horizons_for_model(
                        model_factory_for_name(model_name, seed),
                        train,
                        val,
                        test,
                        seed=seed,
                    )

    all_pred = pd.concat(pred_parts, ignore_index=True)
    pred_path = out_dir / "test_predictions.parquet"
    all_pred.to_parquet(pred_path, index=False)

    per_ba = {
        key: per_ba_metrics(all_pred[all_pred["model"] == key]).to_dict(orient="records")
        for key in pooled
    }

    y = test["demand"].to_numpy()
    preds = {k: all_pred[all_pred["model"] == k]["y_pred"].to_numpy() for k in pooled}
    dm_pairs = [
        ("naive", "day_ahead"),
        ("naive", "lightgbm"),
        ("day_ahead", "lightgbm"),
        ("same_hour_yesterday", "lightgbm"),
    ]
    dm = {}
    pvals = []
    names = []
    for a, b in dm_pairs:
        if a not in preds or b not in preds:
            continue
        name = f"{a}_vs_{b}"
        dm[name] = dm_pair(y, preds[a], preds[b])
        pvals.append(dm[name]["p_value"])
        names.append(name)

    bh = {}
    if pvals:
        reject, adj = benjamini_hochberg(np.array(pvals))
        bh = {names[i]: {"reject_fdr_0.05": bool(reject[i]), "p_adj": float(adj[i])} for i in range(len(names))}

    report = {
        "seed": seed,
        "pooled_test": pooled,
        "per_ba": per_ba,
        "dm_hln_absolute_h24": dm,
        "benjamini_hochberg_0.05": bh,
        "bootstrap_mae_ci": bootstrap_all,
        "horizons": horizons_all,
        "paths": {"predictions": str(pred_path)},
    }
    report_path = out_dir / "baseline_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", report_path)
    return report
