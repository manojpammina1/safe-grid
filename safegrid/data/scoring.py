"""Approved scoring cohorts, retaining the validation feature definitions."""

from pathlib import Path

import pandas as pd

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.eia930_bulk import read_balance_csv
from safegrid.data.leakage import legacy_lags
from safegrid.features.weather import hdh_cdh


def assemble_scoring_frames(root: Path, folder: Path, split: str, cells: list[str]):
    data = pd.read_parquet(folder / "calendar.parquet")
    if split not in {"H1", "H2"} or split not in set(data.split):
        raise ValueError("Missing authorized scoring split")
    definitions = {name: load_feature_tier(name) for name in cells}
    weather = pd.concat(
        [
            pd.read_parquet(
                root / "data/processed/eia930_v5_weather_approved.parquet",
                columns=["timestamp", "ba_id", "temp_f"],
            ),
            pd.read_parquet(folder / "observed_weather.parquet"),
            *(
                [pd.read_parquet(root / "outputs/holdout/H1/data/observed_weather.parquet")]
                if split == "H2"
                else []
            ),
        ],
        ignore_index=True,
    )
    data = data.merge(weather, on=["ba_id", "timestamp"], how="left", validate="one_to_one")
    data["hdh"], data["cdh"] = hdh_cdh(data.temp_f)
    forecasts = pd.concat(
        [
            pd.read_parquet(root / "data/processed/eia930_v5_hrrr_forecasts.parquet"),
            pd.read_parquet(folder / "hrrr.parquet"),
            *(
                [pd.read_parquet(root / "outputs/holdout/H1/data/hrrr.parquet")]
                if split == "H2"
                else []
            ),
        ],
        ignore_index=True,
    ).rename(columns={"valid_time_utc": "timestamp"})
    data = data.merge(forecasts, on=["ba_id", "timestamp"], how="left", validate="one_to_one")
    valid = data.temp_fcst_f.notna()
    for column in ["issue_time_utc", "last_modified_utc"]:
        if (data.loc[valid, column] > data.loc[valid, "forecast_origin_utc"]).any():
            raise ValueError("Weather was unavailable at the registered forecast origin")
    data["hdh_fcst"], data["cdh_fcst"] = hdh_cdh(data.temp_fcst_f)
    data = data.sort_values(["ba_id", "timestamp"]).dropna(subset=["demand", "demand_lag_168"])
    for lag in [24, 48]:
        data[f"demand_lag_{lag}"] = data[f"demand_lag_{lag}"].fillna(data.demand_lag_168)
    frames = {name: data.copy() for name in cells}
    if "legacy_rowshift" in cells:
        warmup = read_balance_csv(root / "data/raw/eia930/zenodo-23856424/eia930-2022half1.zip")
        frames["legacy_rowshift"] = legacy_lags(data, warmup)
    keys = pd.MultiIndex.from_frame(data[["ba_id", "timestamp"]])
    for name, frame in frames.items():
        usable = frame.dropna(subset=definitions[name].resolve(frame.columns))
        keys = keys.intersection(pd.MultiIndex.from_frame(usable[["ba_id", "timestamp"]]))
    for name, frame in frames.items():
        keep = pd.MultiIndex.from_frame(frame[["ba_id", "timestamp"]]).isin(keys)
        frames[name] = frame.loc[keep].sort_values(["ba_id", "timestamp"]).reset_index(drop=True)
        score = frames[name].loc[frames[name].split == split]
        if set(score.ba_id) != set(data.ba_id):
            raise ValueError(f"An entire registered BA has no usable rows in {name}")
    primary = data.dropna(subset=load_feature_tier("dfout_wfcst").allowed_columns)
    return frames, primary.sort_values(["ba_id", "timestamp"]).reset_index(drop=True)


def check_development_reproduction(frame: pd.DataFrame, original: Path, tier_name: str):
    tier = load_feature_tier(tier_name)
    columns = list(
        dict.fromkeys(
            [
                "ba_id",
                "timestamp",
                "forecast_origin_utc",
                "split",
                "demand",
                "demand_forecast",
                "demand_lag_168",
                *tier.allowed_columns,
            ]
        )
    )
    expected = pd.read_parquet(original, columns=columns)
    actual = frame.loc[frame.split.isin(["train", "val"]), columns]
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected.reset_index(drop=True), check_exact=True
    )
