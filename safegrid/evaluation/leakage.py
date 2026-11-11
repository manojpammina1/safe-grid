"""Shared leakage metrics with a training-only normalization denominator."""

import numpy as np
import pandas as pd


def per_ba_metrics(
    predictions: pd.DataFrame,
    train_means: dict[str, float],
    timezones: dict[str, str],
    train_seasonal_mae: dict[str, float] | None = None,
) -> dict:
    result = {}
    for ba, rows in predictions.groupby("ba_id"):
        y = rows["y"].to_numpy()
        error = np.abs(y - rows["yhat"].to_numpy())
        if not np.isfinite(error).all() or train_means[ba] <= 0:
            raise ValueError(f"{ba} has invalid predictions or a training denominator")
        reference = (
            train_seasonal_mae[ba]
            if train_seasonal_mae is not None
            else np.abs(y - rows["seasonal_naive"].to_numpy()).mean()
        )
        local = pd.to_datetime(rows["target_utc"], utc=True).dt.tz_convert(timezones[ba])
        work = rows.assign(day=local.dt.date)
        daily = work.groupby("day")
        peaks = daily[["y", "yhat"]].max()
        peak_errors = (peaks["y"] - peaks["yhat"]).abs()
        actual_times = work.loc[daily["y"].idxmax(), "target_utc"].reset_index(drop=True)
        predicted_times = work.loc[daily["yhat"].idxmax(), "target_utc"].reset_index(drop=True)
        peak_hours = (actual_times - predicted_times).abs().dt.total_seconds() / 3600
        result[ba] = {
            "nmae": float(error.mean() / train_means[ba]),
            "mae": float(error.mean()),
            "mase": float(error.mean() / reference) if reference > 0 else None,
            "daily_peak_mae": float(peak_errors.mean()),
            "peak_timing_error_h": float(peak_hours.mean()),
            "n": len(rows),
        }
    return result
