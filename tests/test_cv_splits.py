import numpy as np
import pandas as pd

from safegrid.evaluation.cv import rolling_origin_cv


def test_rolling_origin_cv_six_folds():
    ts = pd.date_range("2022-01-01", periods=24 * 400, freq="h")
    folds = rolling_origin_cv(ts, n_folds=6, test_days=30)
    assert len(folds) == 6
    for f in folds:
        assert len(f.train_idx) > 0
        assert len(f.test_idx) > 0
        assert not np.intersect1d(f.train_idx, f.test_idx).size


def test_folds_chronological():
    ts = pd.date_range("2022-01-01", periods=24 * 200, freq="h")
    folds = rolling_origin_cv(ts, n_folds=3, test_days=14)
    for f in folds:
        train_ts = ts[f.train_idx]
        test_ts = ts[f.test_idx]
        assert train_ts.max() < test_ts.min()
