"""Common development rows for the leakage factorial."""

from pathlib import Path

import pandas as pd

from safegrid.config.forecast_task import FeatureTier, load_feature_tier
from safegrid.data.eia930_bulk import read_balance_csv
from safegrid.data.holdout import read_development
from safegrid.data.noaa import BA_REPORTING_TIMEZONE
from safegrid.features.lags import add_lag_features
from safegrid.features.weather import hdh_cdh


def legacy_lags(data: pd.DataFrame, warmup: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    for ba, original in data.groupby("ba_id"):
        sub = original
        if warmup is not None:
            history = warmup.loc[warmup["ba_id"] == ba].copy()
            history["timestamp"] = history["timestamp_utc"]
            history["local_timestamp"] = (
                history["timestamp_utc"].dt.tz_convert(BA_REPORTING_TIMEZONE[ba]).dt.tz_localize(None)
            )
            history = history.loc[history["timestamp"] < sub["timestamp"].min()]
            sub = pd.concat([history, sub], ignore_index=True)
        retained = sub.dropna(subset=["demand"]).sort_values("timestamp")
        retained = retained.drop_duplicates("local_timestamp")
        shifted = add_lag_features(retained, lags=[24, 48, 168], lag_mode="rowshift")
        lookup = shifted.set_index("local_timestamp")
        result = original.copy()
        for lag in (24, 48, 168):
            result[f"demand_lag_{lag}"] = result["local_timestamp"].map(lookup[f"demand_lag_{lag}"])
        frames.append(result)
    return pd.concat(frames).sort_values(["ba_id", "timestamp"]).reset_index(drop=True)


def load_leakage_frames(
    root: Path,
    tiers: list[str],
    *,
    forecast_path: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, FeatureTier], dict]:
    definitions = {name: load_feature_tier(name) for name in tiers}
    source = root / "data/processed/eia930_v5_t0_development.parquet"
    metadata = read_development(source, ["local_timestamp", "split"])
    if (metadata["local_timestamp"] >= pd.Timestamp("2025-01-01")).any():
        raise PermissionError("Sealed dates cannot enter the development factorial")
    base = load_feature_tier("dfout_wnone")
    columns = [
        "timestamp", "local_timestamp", "forecast_origin_utc", "ba_id", "split", "demand",
        "demand_forecast", *base.allowed_columns,
    ]
    data = read_development(source, list(dict.fromkeys(columns)))
    data = data.sort_values(["ba_id", "timestamp"]).reset_index(drop=True)
    if any(tier.weather == "observed" for tier in definitions.values()):
        weather = pd.read_parquet(
            root / "data/processed/eia930_v5_weather_approved.parquet",
            columns=["timestamp", "ba_id", "temp_f"],
        )
        data = data.merge(weather, on=["timestamp", "ba_id"], how="left", validate="one_to_one")
        data["hdh"], data["cdh"] = hdh_cdh(data["temp_f"])
    if any(tier.weather == "forecast" for tier in definitions.values()):
        if forecast_path is None or not forecast_path.is_file():
            raise FileNotFoundError("Forecast-weather cells require a verified HRRR artifact")
        forecasts = pd.read_parquet(forecast_path)
        forecasts["issue_time_utc"] = pd.to_datetime(forecasts["issue_time_utc"], utc=True)
        forecasts["last_modified_utc"] = pd.to_datetime(forecasts["last_modified_utc"], utc=True)
        forecasts = forecasts.rename(columns={"valid_time_utc": "timestamp"})
        data = data.merge(forecasts, on=["timestamp", "ba_id"], how="left", validate="one_to_one")
        valid = data["temp_fcst_f"].notna()
        if (
            (data.loc[valid, "issue_time_utc"] > data.loc[valid, "forecast_origin_utc"]).any()
            or (data.loc[valid, "last_modified_utc"] > data.loc[valid, "forecast_origin_utc"]).any()
        ):
            raise ValueError("HRRR cycle or public availability is after the forecast origin")
        data["hdh_fcst"], data["cdh_fcst"] = hdh_cdh(data["temp_fcst_f"])
    data = data.dropna(subset=["demand", "demand_lag_168"]).copy()
    for lag in (24, 48):
        data[f"demand_lag_{lag}"] = data[f"demand_lag_{lag}"].fillna(data["demand_lag_168"])
    frames = {name: data.copy() for name in tiers}
    if "legacy_rowshift" in frames:
        warmup = read_balance_csv(root / "data/raw/eia930/zenodo-23856424/eia930-2022half1.zip")
        frames["legacy_rowshift"] = legacy_lags(data, warmup)
    common = pd.MultiIndex.from_frame(data[["ba_id", "timestamp"]])
    before = data.groupby(["ba_id", "split"]).size()
    for name, frame in frames.items():
        features = definitions[name].resolve(frame.columns)
        usable = frame.dropna(subset=features)
        common = common.intersection(pd.MultiIndex.from_frame(usable[["ba_id", "timestamp"]]))
    report = {"normalization": "mean training demand", "rows": {}}
    for name, frame in frames.items():
        keys = pd.MultiIndex.from_frame(frame[["ba_id", "timestamp"]])
        frames[name] = frame.loc[keys.isin(common)].sort_values(
            ["ba_id", "timestamp"]
        ).reset_index(drop=True)
        report["rows"][name] = frames[name]["split"].value_counts().to_dict()
    report["excluded_rows"] = int(before.sum() - len(next(iter(frames.values()))))
    return frames, definitions, report
