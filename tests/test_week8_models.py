"""Unit tests for N-HiTS and Chronos forecasters (mocked heavy deps)."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pandas as pd


def _panel(n_bas: int = 2, n_hours: int = 200) -> pd.DataFrame:
    rows = []
    for ba in range(n_bas):
        for h in range(n_hours):
            ts = pd.Timestamp("2023-01-01") + pd.Timedelta(hours=h)
            rows.append(
                {
                    "ba_id": f"BA{ba}",
                    "timestamp": ts,
                    "demand": 1000.0 + ba * 100 + h,
                    "demand_forecast": 990.0 + h,
                    "demand_lag_24": 980.0,
                    "hour_sin": 0.1,
                    "hour_cos": 0.2,
                }
            )
    return pd.DataFrame(rows)


def test_nhits_fit_predict_smoke(monkeypatch):
    # Patching a dotted attribute imports the real optional native package first.
    # Supply module doubles before importing the adapter under test.
    package, models = ModuleType("neuralforecast"), ModuleType("neuralforecast.models")
    nf_cls = package.NeuralForecast = MagicMock()
    models.NHITS = MagicMock()
    monkeypatch.setitem(sys.modules, "neuralforecast", package)
    monkeypatch.setitem(sys.modules, "neuralforecast.models", models)
    from safegrid.models.nhits import NHITSSmokeForecaster

    nf = MagicMock()
    nf_cls.return_value = nf
    nf.predict.return_value = pd.DataFrame(
        {
            "unique_id": ["BA0", "BA0"],
            "ds": pd.to_datetime(["2023-01-09 12:00:00", "2023-01-09 13:00:00"]),
            "NHITS": [100.0, 101.0],
        }
    )

    df = _panel(n_bas=2, n_hours=250)
    train = df.iloc[:200]
    test = df.iloc[200:202].copy()
    test["timestamp"] = pd.to_datetime(["2023-01-09 12:00:00", "2023-01-09 13:00:00"])

    model = NHITSSmokeForecaster(random_state=0)
    model.fit_frame(train)
    model.set_rollout_context(train)
    pred = model.predict_frame(test)
    assert len(pred) == len(test)
    assert nf.fit.called


def test_chronos_zero_shot_predict(monkeypatch):
    package = ModuleType("chronos")
    pipeline_cls = package.ChronosPipeline = MagicMock()
    monkeypatch.setitem(sys.modules, "chronos", package)
    from safegrid.models.chronos import ChronosZeroShotForecaster

    pipeline = MagicMock()
    pipeline_cls.from_pretrained.return_value = pipeline

    import torch

    forecast = torch.ones(1, 24, 1) * 500.0
    pipeline.predict.return_value = forecast

    df = _panel(n_bas=1, n_hours=600)
    train = df.iloc[:500]
    test = df.iloc[500:505].copy()
    test["timestamp"] = pd.date_range("2023-01-21 12:00", periods=5, freq="h")

    model = ChronosZeroShotForecaster(num_samples=5)
    model.fit_frame(train)
    model.set_rollout_context(train)
    pred = model.predict_frame(test)
    assert len(pred) == len(test)
    assert np.allclose(pred, 500.0)


def test_chronos_fit_on_train_val_flag():
    from safegrid.models.chronos import ChronosZeroShotForecaster

    assert ChronosZeroShotForecaster.fit_on_train_val is True
