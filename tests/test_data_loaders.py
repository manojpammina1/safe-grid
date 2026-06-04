import numpy as np

from safegrid.data.builder import build_sample_dataset, chronological_splits
from safegrid.models.naive import EmpiricalResidualQuantileWrapper, SeasonalNaive168


def test_build_sample_dataset_shape():
    df = build_sample_dataset(n_days=14, seed=0)
    assert len(df) > 0
    assert "demand" in df.columns
    assert "demand_lag_168" in df.columns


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
