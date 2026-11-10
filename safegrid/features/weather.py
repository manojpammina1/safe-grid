"""Weather-derived features (HDH/CDH)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def hdh_cdh(temp_f: pd.Series, base: float = 65.0) -> tuple[pd.Series, pd.Series]:
    t = temp_f.astype(float)
    hdh = np.maximum(0, base - t)
    cdh = np.maximum(0, t - base)
    return pd.Series(hdh, index=temp_f.index), pd.Series(cdh, index=temp_f.index)


def add_weather_features(
    df: pd.DataFrame, temp_col: str = "temp_f", *, group_col: str | None = None
) -> pd.DataFrame:
    out = df.copy()
    if temp_col not in out.columns:
        return out
    hdh, cdh = hdh_cdh(out[temp_col])
    out["hdh"] = hdh
    out["cdh"] = cdh
    temperature = out.groupby(group_col)[temp_col] if group_col else out[temp_col]
    out["temp_lag_1"] = temperature.shift(1)
    out["temp_lag_24"] = temperature.shift(24)
    return out
