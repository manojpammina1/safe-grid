"""Model explainability (SHAP) for tabular forecasters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import resolve_tabular_feature_cols
from safegrid.config.logging_config import get_logger

logger = get_logger("evaluation.explainability")


def fit_lightgbm_median_for_shap(
    train_df: pd.DataFrame,
    *,
    seed: int = 0,
):
    """Fit fair-protocol LightGBM and return (model, feature_cols, X_train)."""
    from safegrid.models.lightgbm_model import LightGBMQuantileForecaster

    feature_cols = resolve_tabular_feature_cols(train_df.columns)
    model = LightGBMQuantileForecaster(random_state=seed, quantiles=[0.5])
    X = train_df[feature_cols].fillna(0.0)
    y = train_df["demand"]
    model.fit(X, y)
    return model, feature_cols, X


def compute_lightgbm_shap(
    model,
    feature_cols: list[str],
    background_df: pd.DataFrame,
    explain_df: pd.DataFrame,
    *,
    max_background: int = 800,
    max_explain: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """TreeExplainer SHAP values for the median-quantile LightGBM booster."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError('SHAP required: pip install -e ".[ml,explain]"') from exc

    median_q = min(model.quantiles, key=lambda q: abs(q - 0.5))
    booster = model._models[median_q]

    rng = np.random.default_rng(seed)
    bg = background_df[feature_cols].fillna(0.0)
    ex = explain_df[feature_cols].fillna(0.0)
    if len(bg) > max_background:
        bg = bg.iloc[rng.choice(len(bg), max_background, replace=False)]
    if len(ex) > max_explain:
        ex = ex.iloc[rng.choice(len(ex), max_explain, replace=False)]

    logger.info("SHAP: background=%s explain=%s features=%s", len(bg), len(ex), len(feature_cols))
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(ex)

    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    ranking["rank"] = ranking.index + 1
    ranking["pct_of_total"] = 100.0 * ranking["mean_abs_shap"] / ranking["mean_abs_shap"].sum()

    return {
        "feature_ranking": ranking,
        "n_background": len(bg),
        "n_explained": len(ex),
        "top_features": ranking.head(10).to_dict(orient="records"),
    }


def save_shap_bar_plot(ranking: pd.DataFrame, out_path: Path, *, top_k: int = 15) -> None:
    """Save horizontal bar chart of mean |SHAP|."""
    import matplotlib.pyplot as plt

    top = ranking.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, top_k * 0.35)))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#2563eb")
    ax.set_xlabel("Mean |SHAP| (MWh impact)")
    ax.set_title("LightGBM feature importance (fair day-ahead, median quantile)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote SHAP bar plot: %s", out_path)
