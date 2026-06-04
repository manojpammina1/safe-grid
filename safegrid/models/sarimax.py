"""Per-BA exponential smoothing baseline (statsmodels; Phase 2 CPU)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger
from safegrid.models.base import BaseForecaster

logger = get_logger("models.sarimax")


class PerBAExponentialSmoothing(BaseForecaster):
    """Seasonal exponential smoothing per BA (24h seasonality)."""

    name = "per_ba_ets"

    def __init__(self, seasonal_periods: int = 24, max_train_rows: int = 8760):
        self.seasonal_periods = seasonal_periods
        self.max_train_rows = max_train_rows
        self._models: dict[str, object] = {}
        self._fallback: float = 0.0

    def fit_frame(self, train_df: pd.DataFrame, target_col: str = "demand") -> "PerBAExponentialSmoothing":
        feats = [c for c in train_df.columns if c not in (target_col, "timestamp", "ba_id")]
        X = train_df[feats + ["ba_id"]]
        return self.fit(X, train_df[target_col])

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        feats = [c for c in df.columns if c not in (target_col, "timestamp", "ba_id")]
        return self.predict(df[feats + ["ba_id"]])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PerBAExponentialSmoothing":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        if "ba_id" not in X.columns:
            raise KeyError("per_ba_ets requires ba_id column")

        self._fallback = float(np.nanmean(y))
        ba_series = X["ba_id"].values
        for ba in pd.unique(ba_series):
            mask = ba_series == ba
            yt = y[mask].to_numpy(dtype=float)
            if len(yt) < self.seasonal_periods * 2:
                continue
            if len(yt) > self.max_train_rows:
                yt = yt[-self.max_train_rows :]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ExponentialSmoothing(
                        yt,
                        trend="add",
                        seasonal="add",
                        seasonal_periods=self.seasonal_periods,
                    ).fit(optimized=True)
                self._models[str(ba)] = model
            except Exception as exc:
                logger.warning("ETS fit failed for %s: %s", ba, exc)
        logger.info("ETS fitted %s / %s BAs", len(self._models), len(pd.unique(ba_series)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.full(len(X), self._fallback, dtype=float)
        if "ba_id" not in X.columns:
            return out
        for ba, model in self._models.items():
            mask = X["ba_id"].values == ba
            n = int(mask.sum())
            if n == 0:
                continue
            try:
                fc = model.forecast(n)
                out[mask] = np.asarray(fc, dtype=float)
            except Exception:
                pass
        return out
