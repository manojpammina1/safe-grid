"""Tests for locked day-ahead forecast task."""

from __future__ import annotations

import pytest

from safegrid.config.forecast_task import (
    assert_no_banned_features,
    load_forecast_task,
    resolve_tabular_feature_cols,
)


def test_banned_features_rejected():
    task = load_forecast_task()
    with pytest.raises(ValueError, match="demand_lag_1"):
        assert_no_banned_features(["demand_lag_24", "demand_lag_1"], task=task)


def test_tabular_features_exclude_near_term_leaks():
    cols = [
        "demand",
        "timestamp",
        "ba_id",
        "demand_lag_1",
        "demand_lag_24",
        "demand_forecast",
        "hour_sin",
        "temp_lag_1",
        "temp_lag_24",
        "demand_roll_mean_24",
        "demand_roll_max_24",
    ]
    features = resolve_tabular_feature_cols(cols)
    assert "demand_lag_1" not in features
    assert "temp_lag_1" not in features
    assert "demand_roll_mean_24" not in features
    assert "demand_lag_24" in features
    assert "demand_forecast" not in features
    assert "temp_lag_24" not in features
    assert load_forecast_task().base_forecast == "demand_lag_168"


def test_horizon_is_24h():
    task = load_forecast_task()
    assert task.horizon_hours == 24
