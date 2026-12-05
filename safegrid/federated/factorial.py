"""Fit one leakage cell and retain predictions on the common validation rows."""

from dataclasses import asdict, replace
from statistics import median

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import FeatureTier
from safegrid.federated.partitions import build_all_clients
from safegrid.federated.validation import (
    NeuralBudget,
    fit_validation_neural_arm,
    validation_nmae,
)
from safegrid.models.lightgbm_model import LightGBMQuantileForecaster


def make_predictions(rows: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "ba_id": rows["ba_id"].to_numpy(),
        "target_utc": rows["timestamp"].to_numpy(),
        "origin_utc": rows["forecast_origin_utc"].to_numpy(),
        "y": rows["demand"].to_numpy(),
        "yhat": predicted,
        "seasonal_naive": rows["demand_lag_168"].to_numpy(),
        "eia_df": rows["demand_forecast"].to_numpy(),
    })


def tree_predictions(
    frame: pd.DataFrame, tier: FeatureTier, arm: str, *, seed: int, leaves: int = 63
) -> tuple[np.ndarray, dict]:
    features = tier.resolve(frame.columns)
    data = frame.sort_values(["ba_id", "timestamp"]).reset_index(drop=True)
    if arm == "pooled_lgbm":
        indicators = pd.get_dummies(data["ba_id"], prefix="ba", dtype=float)
        data = pd.concat([data, indicators], axis=1)
        features = features + indicators.columns.tolist()
        groups = [("pooled", data)]
    elif arm == "local_lgbm":
        groups = data.groupby("ba_id")
    else:
        raise ValueError(f"Unknown tree arm {arm}")
    predicted = pd.Series(index=data.index[data["split"] == "val"], dtype=float)
    tree_counts = {}
    for ba, rows in groups:
        train = rows[rows["split"] == "train"]
        val = rows[rows["split"] == "val"]
        model = LightGBMQuantileForecaster(
            quantiles=[0.5], feature_cols=features, random_state=seed,
            num_leaves=leaves, n_jobs=1,
        )
        model.fit(train[features], train["demand"])
        predicted.loc[val.index] = model.predict(val[features])
        tree_counts[ba] = model._models[0.5].booster_.num_trees()
    if predicted.isna().any():
        raise ValueError("Tree predictions do not cover the shared validation cohort")
    return predicted.to_numpy(), {"num_leaves": leaves, "trees": tree_counts}


def fit_cell_arm(
    frame: pd.DataFrame,
    tier: FeatureTier,
    arm: str,
    budget: NeuralBudget,
    *,
    seed: int,
    settings: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    rows = frame.sort_values(["ba_id", "timestamp"]).reset_index(drop=True)
    validation = rows[rows["split"] == "val"]
    if arm in {"seasonal_naive", "eia_df"}:
        column = "demand_lag_168" if arm == "seasonal_naive" else "demand_forecast"
        return make_predictions(validation, validation[column].to_numpy()), {"gradient_steps": 0}
    if arm in {"local_lgbm", "pooled_lgbm"}:
        prediction, stats = tree_predictions(rows, tier, arm, seed=seed, **(settings or {}))
        return make_predictions(validation, prediction), stats
    clients = build_all_clients(rows, tier=tier, include_test=False, preassigned_splits=True)
    plan = replace(budget, **(settings or {}))
    models, stats = fit_validation_neural_arm(
        arm, clients, plan, seed=seed, normalization="training"
    )
    values = []
    for ba, client in clients.items():
        values.append(models[ba].predict_arrays(
            client.x_val, client.base_val, scaler=client.scaler
        ))
    stats["settings"] = asdict(plan)
    stats["median_validation_nmae"] = median(
        validation_nmae(models, clients, normalization="training").values()
    )
    return make_predictions(validation, np.concatenate(values)), stats
