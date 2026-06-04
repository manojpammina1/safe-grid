"""Temporal and calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd

US_FEDERAL_HOLIDAYS = {
    # Minimal set; expand in Phase 1 with holidays library
    (1, 1), (7, 4), (12, 25),
}


def add_temporal_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    out["hour"] = ts.dt.hour
    out["dow"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["holiday"] = [
        1 if (m, d) in US_FEDERAL_HOLIDAYS else 0 for m, d in zip(ts.dt.month, ts.dt.day)
    ]
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out
