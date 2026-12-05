"""Release schemas and training/history normalization from observed data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def write_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(
        path, index=False, compression="zstd", compression_level=3, row_group_size=131072
    )


def checksum_manifest(root):
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "CHECKSUMS.sha256":
            continue
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        rows.append(f"{digest}  {path.relative_to(root).as_posix()}")
    with (root / "CHECKSUMS.sha256").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(rows) + "\n")
    return rows


def full_normalization(frame, timezones):
    train = frame.loc[frame.split == "train"]
    means = train.groupby("ba_id").demand.mean()
    scales = (
        train.assign(error=(train.demand - train.demand_lag_168).abs())
        .groupby("ba_id")
        .error.mean()
    )
    return {
        ba: {
            "mean_training_load": float(means[ba]),
            "seasonal_training_mae": float(scales[ba]),
            "timezone": timezones[ba],
        }
        for ba in sorted(means.index)
    }


def cold_normalization(raw, common, ba, date, days, zone):
    local = pd.Timestamp(date)
    start = (local - pd.Timedelta(days=days)).tz_localize(zone).tz_convert("UTC")
    origin = local.tz_localize(zone).tz_convert("UTC")
    cutoff = origin - pd.Timedelta(hours=2)
    history = raw.loc[raw.timestamp.ge(start) & raw.timestamp.le(cutoff)].dropna(subset=["demand"])
    history = history.set_index("timestamp").demand
    fitting = common.loc[common.timestamp.ge(start) & common.timestamp.le(cutoff)]
    lag_time = fitting.timestamp - pd.Timedelta(hours=168)
    seasonal = history.reindex(pd.DatetimeIndex(lag_time)).to_numpy()
    available = lag_time + pd.Timedelta(hours=2) <= fitting.forecast_origin_utc
    valid = np.isfinite(seasonal) & available.to_numpy()
    if not len(history) or not valid.any():
        raise ValueError("Released cold-start history cannot support the registered normalization")
    scale = float(np.abs(fitting.loc[valid, "demand"].to_numpy() - seasonal[valid]).mean())
    return {
        "ba_id": ba,
        "k": days,
        "onboarding": date,
        "mean_history_load": float(history.mean()),
        "seasonal_history_mae": scale,
        "available_history_hours": len(history),
        "fitted_target_rows": int(valid.sum()),
    }


def released_data(calendar, observed, forecasts, protocol):
    data = calendar.merge(
        observed[["ba_id", "timestamp", "temp_f"]],
        on=["ba_id", "timestamp"],
        how="left",
        validate="one_to_one",
    )
    columns = [
        "ba_id",
        "valid_time_utc",
        "temp_fcst_f",
        "issue_time_utc",
        "lead_h",
        "last_modified_utc",
    ]
    fcst = forecasts[columns].rename(columns={"valid_time_utc": "timestamp"})
    data = data.merge(fcst, on=["ba_id", "timestamp"], how="left", validate="one_to_one")
    result = pd.DataFrame(
        {
            "ba_id": data.ba_id,
            "target_utc": data.timestamp,
            "target_local": data.local_timestamp,
            "tz": data.ba_id.map(protocol["reporting_timezones"]),
            "origin_utc": data.forecast_origin_utc,
            "demand_mw": data.demand,
            "demand_flag": np.where(
                data.demand.notna(), "reported_unfiltered", "missing_or_nonpositive"
            ),
            "demand_imputed": False,
            "demand_outlier_flag": pd.array([pd.NA] * len(data), dtype="boolean"),
            "eia_df_mw": data.demand_forecast,
            "temp_obs_f": data.temp_f,
            "temp_fcst_f": data.temp_fcst_f,
            "fcst_issue_utc": data.issue_time_utc,
            "fcst_lead_h": data.lead_h,
            "fcst_last_modified_utc": data.last_modified_utc,
            "station_id": data.ba_id.map(
                {ba: v["station_id"] for ba, v in protocol["stations"].items()}
            ),
            "split": data.split,
        }
    )
    for column in [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_holiday",
    ]:
        result[column] = data[column]
    return result.sort_values(["ba_id", "target_utc"]).reset_index(drop=True)


def released_origins(data):
    rows = []
    for (ba, origin), group in data.groupby(["ba_id", "origin_utc"], sort=True):
        rows.append(
            {
                "ba_id": ba,
                "origin_utc": origin,
                "target_timestamps_utc": group.target_utc.sort_values().tolist(),
                "latest_demand_timestamp_utc": origin - pd.Timedelta(hours=2),
            }
        )
    return pd.DataFrame(rows)
