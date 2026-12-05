"""Fixed operator-forecast quality screen, independent of model selection."""

import numpy as np
import pandas as pd


def forecast_quality_flags(frame, timezones, *, multiplier=5.0):
    parts = []
    for ba, rows in frame.groupby("ba_id"):
        local = pd.to_datetime(rows.timestamp, utc=True).dt.tz_convert(timezones[ba])
        daily = (
            rows.assign(
                day=local.dt.strftime("%Y-%m-%d"),
                error=(rows.demand - rows.demand_forecast).abs(),
                invalid=rows.demand_forecast.isna() | rows.demand_forecast.le(0),
            )
            .groupby(["split", "day"])
            .agg(
                daily_mae=("error", "mean"), invalid=("invalid", "any"), hours=("timestamp", "size")
            )
            .reset_index()
        )
        reference = daily.loc[(daily.split == "train") & ~daily.invalid, "daily_mae"].median()
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError(f"UNKNOWN training forecast-error reference for {ba}")
        daily["ba_id"] = ba
        daily["training_median_daily_mae"] = reference
        daily["threshold"] = multiplier * reference
        daily["flagged"] = daily.invalid | (daily.daily_mae > daily.threshold)
        daily["reason"] = np.where(
            daily.invalid,
            "missing/nonpositive forecast",
            np.where(daily.flagged, "daily MAE exceeds fixed threshold", ""),
        )
        parts.append(daily)
    return pd.concat(parts, ignore_index=True)
