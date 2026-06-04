"""Rolling window features."""

from __future__ import annotations

import pandas as pd


def add_rolling_features(
    df: pd.DataFrame,
    col: str = "demand",
    windows: list[int] | None = None,
    group_col: str | None = None,
) -> pd.DataFrame:
    out = df.copy()
    windows = windows or [24, 168]
    for w in windows:
        if group_col:
            g = out.groupby(group_col)[col]
            out[f"{col}_roll_mean_{w}"] = g.transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).mean()
            )
            if w == 24:
                out[f"{col}_roll_max_{w}"] = g.transform(
                    lambda s: s.shift(1).rolling(w, min_periods=1).max()
                )
        else:
            shifted = out[col].shift(1)
            out[f"{col}_roll_mean_{w}"] = shifted.rolling(w, min_periods=1).mean()
            if w == 24:
                out[f"{col}_roll_max_{w}"] = shifted.rolling(w, min_periods=1).max()
    return out
