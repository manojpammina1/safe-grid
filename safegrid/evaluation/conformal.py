"""Split conformal prediction for calibrated intervals."""

from __future__ import annotations

import numpy as np


class SplitConformalPredictor:
    """Distribution-free prediction intervals from validation residuals."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.quantile: float | None = None

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray) -> "SplitConformalPredictor":
        residuals = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        n = len(residuals)
        q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        q_level = min(q_level, 1.0)
        self.quantile = float(np.quantile(residuals, q_level, method="higher"))
        return self

    def predict_interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.quantile is None:
            raise RuntimeError("Call fit() before predict_interval()")
        y_pred = np.asarray(y_pred, dtype=float)
        lower = y_pred - self.quantile
        upper = y_pred + self.quantile
        return lower, upper
