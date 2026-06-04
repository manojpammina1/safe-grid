"""LightGBM quantile regression forecaster (Phase 2 baseline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger, log_step
from safegrid.models.base import BaseForecaster

logger = get_logger("models.lightgbm")


class LightGBMQuantileForecaster(BaseForecaster):
    """Separate LightGBM models per quantile (locked Phase 2 protocol)."""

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
    ):
        self.quantiles = quantiles or [0.05, 0.5, 0.95]
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self._models: dict[float, object] = {}
        self._median_q = min(self.quantiles, key=lambda q: abs(q - 0.5))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMQuantileForecaster":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is required for LightGBMQuantileForecaster. "
                'Install with: pip install -e ".[ml]"'
            ) from exc

        Xn = X.select_dtypes(include=["number"]).fillna(0.0)
        n_features = Xn.shape[1]
        logger.info(
            "LightGBM fit: rows=%s features=%s trees=%s quantiles=%s device=cpu",
            len(Xn),
            n_features,
            self.n_estimators,
            self.quantiles,
        )
        for i, q in enumerate(self.quantiles, start=1):
            with log_step(logger, "lgbm_fit_quantile", quantile=q, index=f"{i}/{len(self.quantiles)}"):
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    num_leaves=self.num_leaves,
                    subsample=self.subsample,
                    colsample_bytree=self.colsample_bytree,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbose=-1,
                )
                model.fit(Xn, y)
                self._models[q] = model
        logger.info("LightGBM fit complete (%s models)", len(self._models))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._models:
            raise RuntimeError("Model not fitted")
        Xn = X.select_dtypes(include=["number"]).fillna(0.0)
        return self._models[self._median_q].predict(Xn)

    def predict_quantiles(
        self, X: pd.DataFrame, quantiles: list[float] | None = None
    ) -> dict[float, np.ndarray]:
        if not self._models:
            raise RuntimeError("Model not fitted")
        qs = quantiles or self.quantiles
        Xn = X.select_dtypes(include=["number"]).fillna(0.0)
        return {q: self._models[q].predict(Xn) for q in qs if q in self._models}
