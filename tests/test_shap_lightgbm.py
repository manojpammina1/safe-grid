"""Smoke test for LightGBM SHAP (tiny synthetic frame)."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("shap")

from safegrid.config.forecast_task import get_forecast_task
from safegrid.evaluation.explainability import compute_lightgbm_shap, fit_lightgbm_median_for_shap


def _tiny_frame(n: int = 80) -> pd.DataFrame:
    task = get_forecast_task()
    rows = []
    for i in range(n):
        row = {c: float(i % 7) for c in task.tabular_features}
        row.update(
            {
                "demand": 1000.0 + i,
                "timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i),
                "ba_id": "TVA",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def test_lightgbm_shap_smoke():
    df = _tiny_frame(120)
    train, test = df.iloc[:80], df.iloc[80:]
    model, cols, _ = fit_lightgbm_median_for_shap(train, seed=0)
    result = compute_lightgbm_shap(model, cols, train, test, max_background=30, max_explain=20, seed=0)
    assert len(result["feature_ranking"]) == len(cols)
    assert result["top_features"][0]["feature"] in cols
