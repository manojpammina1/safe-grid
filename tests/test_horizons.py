import numpy as np
import pandas as pd

from safegrid.evaluation.horizons import add_horizon_target, evaluate_horizon
from safegrid.models.naive import SeasonalNaive168


def _mini_panel(n=200):
    ts = pd.date_range("2022-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            "timestamp": np.tile(ts, 2),
            "ba_id": ["A"] * n + ["B"] * n,
            "demand": np.random.default_rng(0).random(2 * n) * 1000,
            "demand_lag_1": 1.0,
            "demand_lag_24": 2.0,
            "demand_lag_168": 3.0,
        }
    )


def test_add_horizon_target_drops_tail():
    df = _mini_panel(50)
    h1 = add_horizon_target(df, 1)
    assert len(h1) == len(df) - 1 * 2  # per BA one row dropped


def test_evaluate_horizon_runs():
    df = _mini_panel(300)
    tr = df.iloc[:400]
    va = df.iloc[400:450]
    te = df.iloc[450:]
    out = evaluate_horizon(lambda: SeasonalNaive168(), tr, va, te, 168, seed=0)
    assert "mae" in out
    assert out["horizon"] == 168
