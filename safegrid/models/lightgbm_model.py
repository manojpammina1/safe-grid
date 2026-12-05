"""LightGBM quantile regression forecaster (Phase 2 baseline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import get_forecast_task, resolve_tabular_feature_cols
from safegrid.config.logging_config import get_logger, log_step
from safegrid.models.base import BaseForecaster

logger = get_logger("models.lightgbm")


class LightGBMQuantileForecaster(BaseForecaster):
    """Separate LightGBM models per quantile (locked day-ahead protocol)."""

    name = "lightgbm_quantile"

    def __init__(
        self,
        quantiles: list[float] | None = None,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 0,
        feature_cols: list[str] | None = None,
        min_child_samples: int = 20,
        n_jobs: int = -1,
    ):
        self.quantiles = quantiles or [0.05, 0.5, 0.95]
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self._feature_cols = feature_cols
        self.min_child_samples = min_child_samples
        self.n_jobs = n_jobs
        self._models: dict[float, object] = {}
        self._median_q = min(self.quantiles, key=lambda q: abs(q - 0.5))

    def _resolve_features(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._feature_cols is None:
            self._feature_cols = resolve_tabular_feature_cols(X.columns)
        missing = [c for c in self._feature_cols if c not in X.columns]
        if missing:
            raise KeyError(f"Missing forecast-task features in frame: {missing}")
        return X[self._feature_cols].fillna(0.0)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMQuantileForecaster":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is required for LightGBMQuantileForecaster. "
                'Install with: pip install -e ".[ml]"'
            ) from exc

        Xn = self._resolve_features(X)
        task = get_forecast_task()
        logger.info(
            "LightGBM fit: rows=%s features=%s (task=%s) trees=%s quantiles=%s",
            len(Xn),
            Xn.shape[1],
            task.name,
            self.n_estimators,
            self.quantiles,
        )
        for i, q in enumerate(self.quantiles, start=1):
            with log_step(
                logger, "lgbm_fit_quantile", quantile=q, index=f"{i}/{len(self.quantiles)}"
            ):
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    num_leaves=self.num_leaves,
                    subsample=self.subsample,
                    colsample_bytree=self.colsample_bytree,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    min_child_samples=self.min_child_samples,
                    verbose=-1,
                )
                model.fit(Xn, y)
                self._models[q] = model
        logger.info("LightGBM fit complete (%s models)", len(self._models))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._models:
            raise RuntimeError("Model not fitted")
        Xn = self._resolve_features(X)
        return self._models[self._median_q].predict(Xn)

    def predict_quantiles(
        self, X: pd.DataFrame, quantiles: list[float] | None = None, **kwargs
    ) -> dict[float, np.ndarray]:
        if not self._models:
            raise RuntimeError("Model not fitted")
        qs = quantiles or self.quantiles
        Xn = self._resolve_features(X)
        return {q: self._models[q].predict(Xn) for q in qs if q in self._models}
