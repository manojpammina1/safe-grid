"""Abstract forecasting model interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """All models implement fit, predict, and optional quantile predict."""

    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseForecaster":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...

    def predict_quantiles(
        self, X: pd.DataFrame, quantiles: list[float]
    ) -> dict[float, np.ndarray]:
        point = self.predict(X)
        return {q: point.copy() for q in quantiles}
