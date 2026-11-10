import numpy as np
import pandas as pd

from safegrid.data.builder import build_sample_dataset, chronological_splits
from safegrid.features.weather import add_weather_features
from safegrid.models.naive import EmpiricalResidualQuantileWrapper, SeasonalNaive168


def test_build_sample_dataset_shape():
    df = build_sample_dataset(n_days=14, seed=0)
    assert len(df) > 0
    assert "demand" in df.columns
    assert "demand_lag_168" in df.columns


def test_temperature_lags_stay_within_each_ba():
    df = pd.DataFrame({"ba_id": ["A"] * 25 + ["B"] * 25, "temp_f": range(50)})

    featured = add_weather_features(df, group_col="ba_id")
    second_ba = featured.loc[featured["ba_id"] == "B"].reset_index(drop=True)

    assert pd.isna(second_ba.loc[0, "temp_lag_1"])
    assert second_ba.loc[1, "temp_lag_1"] == 25
    assert second_ba.loc[:23, "temp_lag_24"].isna().all()
    assert second_ba.loc[24, "temp_lag_24"] == 25


def test_chronological_splits_no_overlap():
    df = build_sample_dataset(n_days=31, seed=0)
    train, val, test = chronological_splits(df)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()


def test_seasonal_naive_runs():
    df = build_sample_dataset(n_days=31, seed=0)
    train, val, test = chronological_splits(df)
    feats = [c for c in df.columns if c not in ("demand", "timestamp", "ba_id")]
    model = EmpiricalResidualQuantileWrapper(SeasonalNaive168())
    model.fit(train[feats], train["demand"])
    pred = model.predict(test[feats])
    assert len(pred) == len(test)
    assert np.all(np.isfinite(pred))
