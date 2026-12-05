"""Paired, BA-level summaries; resampling units are operators, never hourly rows."""

import numpy as np


def ba_bootstrap(values, *, resamples=10000, seed=2026):
    values = np.asarray(values, dtype=float).ravel()
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires finite BA-level values")
    rng = np.random.default_rng(seed)
    medians = np.median(values[rng.integers(0, len(values), (resamples, len(values)))], axis=1)
    return {
        "median": float(np.median(values)),
        "ci_lower": float(np.quantile(medians, 0.025)),
        "ci_upper": float(np.quantile(medians, 0.975)),
        "n_bas": len(values),
        "resamples": resamples,
        "seed": seed,
    }


def holm(p_values):
    p = np.asarray(p_values, dtype=float).ravel()
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Holm requires p values in [0, 1]")
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted
