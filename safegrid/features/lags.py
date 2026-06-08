"""Lag features for hourly load."""

from __future__ import annotations

import pandas as pd

DEFAULT_LAGS = [1, 24, 48, 168]


def add_lag_features(
    df: pd.DataFrame,
    col: str = "demand",
    lags: list[int] | None = None,
    group_col: str | None = None,
) -> pd.DataFrame:
    out = df.copy()
    lags = lags or DEFAULT_LAGS
    if group_col:
        for lag in lags:
            out[f"{col}_lag_{lag}"] = out.groupby(group_col)[col].shift(lag)
    else:
        for lag in lags:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)
    if 168 in lags:
        out[f"{col}_same_hour_last_week"] = out[f"{col}_lag_{168}"]
    return out
