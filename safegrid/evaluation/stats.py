"""Statistical tests and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from scipy import stats


def diebold_mariano(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
    loss: str = "squared",
) -> tuple[float, float]:
    """Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) small-sample correction.

    Returns (DM statistic, p-value, two-sided).
    """
    e1 = np.asarray(e1, dtype=float).ravel()
    e2 = np.asarray(e2, dtype=float).ravel()
    if len(e1) != len(e2):
        raise ValueError("Error series must have equal length")

    if loss == "squared":
        d = e1**2 - e2**2
    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"Unknown loss: {loss}")

    n = len(d)
    d_bar = np.mean(d)
    gamma0 = np.var(d, ddof=1)
    if h > 1:
        for k in range(1, h):
            gamma_k = np.cov(d[k:], d[:-k], ddof=1)[0, 1]
            gamma0 += 2 * gamma_k

    if gamma0 <= 0:
        return 0.0, 1.0

    dm = d_bar / np.sqrt(gamma0 / n)
    # HLN correction
    dm_hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) * dm
    p_value = 2.0 * (1.0 - stats.t.cdf(np.abs(dm_hln), df=n - 1))
    return float(dm_hln), float(p_value)


def wilcoxon_signed_rank(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """Wilcoxon signed-rank test on absolute errors."""
    stat, p = stats.wilcoxon(np.abs(e1), np.abs(e2), alternative="two-sided")
    return float(stat), float(p)


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """BH-FDR correction. Returns (reject mask, adjusted p-values)."""
    p = np.asarray(p_values, dtype=float).ravel()
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]

    adj_sorted = np.empty(n)
    adj_sorted[-1] = min(1.0, ranked[-1])
    for i in range(n - 2, -1, -1):
        raw = ranked[i] * n / (i + 1)
        adj_sorted[i] = min(raw, adj_sorted[i + 1], 1.0)

    adjusted = np.empty(n)
    adjusted[order] = adj_sorted

    reject = np.zeros(n, dtype=bool)
    reject[order] = adj_sorted <= alpha
    return reject, adjusted


def stationary_bootstrap(
    data: np.ndarray,
    n_bootstrap: int = 1000,
    block_mean: float = 168.0,
    stat_fn: callable | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Politis-Romano stationary bootstrap (Politis & Romano, 1994).

    block_mean: expected block length (168 hours = 1 week for hourly data).
    """
    rng = rng or np.random.default_rng()
    x = np.asarray(data, dtype=float).ravel()
    n = len(x)
    p = 1.0 / block_mean
    stat_fn = stat_fn or np.mean

    boot_stats = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        sample = np.empty(n)
        idx = rng.integers(0, n)
        for t in range(n):
            sample[t] = x[idx]
            if rng.random() < p:
                idx = rng.integers(0, n)
            else:
                idx = (idx + 1) % n
        boot_stats[b] = stat_fn(sample)
    return boot_stats


def bootstrap_ci(
    data: np.ndarray,
    stat_fn: callable | None = None,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    block_mean: float = 168.0,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Return (point estimate, lower CI, upper CI) via stationary bootstrap."""
    x = np.asarray(data, dtype=float).ravel()
    stat_fn = stat_fn or np.mean
    point = float(stat_fn(x))
    boot = stationary_bootstrap(x, n_bootstrap, block_mean, stat_fn, rng)
    lower = float(np.percentile(boot, 100 * alpha / 2))
    upper = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return point, lower, upper


def mean_std_across_seeds(values: list[np.ndarray] | np.ndarray) -> tuple[float, float]:
    """Mean ± std across seed runs (each seed is a scalar metric)."""
    arr = np.asarray(values, dtype=float).ravel()
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)
