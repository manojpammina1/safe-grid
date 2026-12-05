"""Trainer fast path for rolling deep models (no duplicate predict passes)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from safegrid.models.base import BaseForecaster
from safegrid.training.trainer import run_single_experiment


class _RollingStub(BaseForecaster):
    name = "nhits"
    fit_on_train_val = True

    def __init__(self):
        self.predict_calls = 0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_RollingStub":
        return self

    def fit_frame(self, train_df: pd.DataFrame, target_col: str = "demand") -> "_RollingStub":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.predict_calls += 1
        return np.ones(len(X))

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        self.predict_calls += 1
        return np.full(len(df), 1000.0)

    def predict_quantiles(self, X, quantiles, target_col="demand"):
        raise AssertionError("should not re-run rolling predict for quantiles")


def _tiny_df(n: int) -> pd.DataFrame:
    ts = pd.date_range("2023-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            "ba_id": ["BA0"] * n,
            "timestamp": ts,
            "demand": np.linspace(1000, 1100, n),
            "demand_forecast": np.linspace(990, 1090, n),
            "hour_sin": 0.0,
            "hour_cos": 1.0,
        }
    )


def test_rolling_model_single_predict_pass():
    train = _tiny_df(48)
    val = _tiny_df(24)
    test = _tiny_df(24)
    model = _RollingStub()
    model.set_rollout_context = MagicMock()

    result = run_single_experiment(
        model=model,
        train_df=train,
        val_df=val,
        test_df=test,
        seed=0,
        wandb_enabled=False,
    )

    assert model.predict_calls == 1
    assert result.conformal_coverage is None
    assert "mae" in result.metrics
