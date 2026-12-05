"""Seasonal naive baseline models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safegrid.models.base import BaseForecaster


class SeasonalNaive168(BaseForecaster):
    """Predict demand using same hour last week (lag 168)."""

    name = "seasonal_naive_168"

    def __init__(self, demand_col: str = "demand_lag_168"):
        self.demand_col = demand_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaive168":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.demand_col not in X.columns:
            raise KeyError(f"Missing column {self.demand_col}")
        return X[self.demand_col].to_numpy(dtype=float)


class SameHourYesterday(BaseForecaster):
    """Predict demand using same hour yesterday (lag 24)."""

    name = "same_hour_yesterday"

    def __init__(self, demand_col: str = "demand_lag_24"):
        self.demand_col = demand_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SameHourYesterday":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.demand_col not in X.columns:
            raise KeyError(f"Missing column {self.demand_col}")
        return X[self.demand_col].to_numpy(dtype=float)


class EIADayAheadForecast(BaseForecaster):
    """Operational anchor: EIA published day-ahead demand forecast."""

    name = "eia_day_ahead"

    def __init__(self, forecast_col: str = "demand_forecast"):
        self.forecast_col = forecast_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EIADayAheadForecast":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.forecast_col not in X.columns:
            raise KeyError(f"Missing column {self.forecast_col}")
        return X[self.forecast_col].to_numpy(dtype=float)


class EmpiricalResidualQuantileWrapper(BaseForecaster):
    """Wrap a point forecaster with empirical residual quantiles from training."""

    def __init__(self, base: BaseForecaster, quantiles: list[float] | None = None):
        self.base = base
        self.quantiles = quantiles or [0.1, 0.5, 0.9]
        self.residuals: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EmpiricalResidualQuantileWrapper":
        self.base.fit(X, y)
        pred = self.base.predict(X)
        self.residuals = (y.to_numpy(dtype=float) - pred)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.base.predict(X)

    def predict_quantiles(
        self, X: pd.DataFrame, quantiles: list[float] | None = None, target_col: str = "demand"
    ) -> dict[float, np.ndarray]:
        if self.residuals is None:
            raise RuntimeError("Model not fitted")
        qs = quantiles or self.quantiles
        point = self.predict(X)
        qvals = {q: np.quantile(self.residuals, q) for q in qs}
        return {q: point + qvals[q] for q in qs}
