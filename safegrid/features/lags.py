"""Lag features for hourly load."""

from __future__ import annotations

import pandas as pd

DEFAULT_LAGS = [1, 24, 48, 168]


def add_lag_features(
    df: pd.DataFrame,
    col: str = "demand",
    lags: list[int] | None = None,
    group_col: str | None = None,
    *,
    lag_mode: str = "timestamp",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    out = df.copy()
    lags = lags or DEFAULT_LAGS
    if lag_mode not in {"timestamp", "rowshift"}:
        raise ValueError(f"Unknown lag mode {lag_mode}")
    if any(lag <= 0 for lag in lags):
        raise ValueError("Forecast lags must be positive")
    if lag_mode == "rowshift":
        series = out.groupby(group_col)[col] if group_col else out[col]
        for lag in lags:
            out[f"{col}_lag_{lag}"] = series.shift(lag)
    else:
        times = pd.to_datetime(out[timestamp_col])
        keys = [out[group_col], times] if group_col else [times]
        index = pd.MultiIndex.from_arrays(keys) if group_col else pd.DatetimeIndex(times)
        if index.has_duplicates:
            raise ValueError("Timestamp lags require unique UTC instants within each BA")
        values = pd.Series(out[col].to_numpy(), index=index)
        for lag in lags:
            previous = times - pd.Timedelta(hours=lag)
            lookup = (
                pd.MultiIndex.from_arrays([out[group_col], previous])
                if group_col else pd.DatetimeIndex(previous)
            )
            out[f"{col}_lag_{lag}"] = values.reindex(lookup).to_numpy()
    if 168 in lags:
        out[f"{col}_same_hour_last_week"] = out[f"{col}_lag_{168}"]
    return out
