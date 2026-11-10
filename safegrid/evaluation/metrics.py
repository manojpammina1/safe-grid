"""Point and probabilistic forecast metrics."""

from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def normalized_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return MAE divided by mean observed demand, as a fraction."""
    actual, predicted = _align(y_true, y_pred)
    if len(actual) == 0 or len(actual) != np.size(y_true):
        return float("nan")
    mean_demand = float(actual.mean())
    if mean_demand <= 0:
        return float("nan")
    return float(np.abs(actual - predicted).mean() / mean_demand)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def pinball_loss(
    y_true: np.ndarray,
    y_quantile: np.ndarray,
    quantile: float,
) -> float:
    """Mean pinball (quantile) loss for a single quantile level."""
    y_true, y_quantile = _align(y_true, y_quantile)
    err = y_true - y_quantile
    loss = np.maximum(quantile * err, (quantile - 1.0) * err)
    return float(np.mean(loss))


def pinball_loss_multi(
    y_true: np.ndarray,
    y_quantiles: np.ndarray,
    quantiles: list[float],
) -> float:
    """Average pinball loss across quantile levels."""
    if y_quantiles.ndim == 1:
        if len(quantiles) != 1:
            raise ValueError("Single quantile prediction requires one quantile level")
        return pinball_loss(y_true, y_quantiles, quantiles[0])
    losses = [
        pinball_loss(y_true, y_quantiles[:, i], q) for i, q in enumerate(quantiles)
    ]
    return float(np.mean(losses))


def crps_empirical(y_true: np.ndarray, y_samples: np.ndarray) -> float:
    """CRPS from Monte Carlo samples (shape: n_samples x n_obs)."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    samples = np.asarray(y_samples, dtype=float)
    if samples.ndim != 2:
        raise ValueError("y_samples must be 2D (n_samples, n_obs)")
    n_samples, n_obs = samples.shape
    if n_obs != len(y_true):
        raise ValueError("Sample count must match y_true length")

    term1 = np.mean(np.abs(samples - y_true), axis=0)
    diffs = np.abs(samples[:, None, :] - samples[None, :, :])
    term2 = np.sum(diffs, axis=(0, 1)) / (2 * n_samples * n_samples)
    return float(np.mean(term1 - term2))


def coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of observations inside [lower, upper]."""
    y_true, lower, upper = _align3(y_true, lower, upper)
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside))


def peak_mae(y_true: np.ndarray, y_pred: np.ndarray, top_frac: float = 0.05) -> float:
    """MAE on the top fraction of demand observations (peak hours)."""
    y_true, y_pred = _align(y_true, y_pred)
    k = max(1, int(len(y_true) * top_frac))
    idx = np.argsort(y_true)[-k:]
    return float(np.mean(np.abs(y_true[idx] - y_pred[idx])))


def top100_mape(y_true: np.ndarray, y_pred: np.ndarray, k: int = 100) -> float:
    """MAPE on the k highest-demand observations."""
    y_true, y_pred = _align(y_true, y_pred)
    k = min(k, len(y_true))
    idx = np.argsort(y_true)[-k:]
    denom = np.maximum(np.abs(y_true[idx]), 1e-8)
    return float(np.mean(np.abs(y_true[idx] - y_pred[idx]) / denom) * 100.0)


def compute_all_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "peak_mae": peak_mae(y_true, y_pred),
        "top100_mape": top100_mape(y_true, y_pred),
    }


def _align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} vs {len(b)}")
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def _align3(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    c = np.asarray(c, dtype=float).ravel()
    if not (len(a) == len(b) == len(c)):
        raise ValueError("Length mismatch among arrays")
    mask = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    return a[mask], b[mask], c[mask]
