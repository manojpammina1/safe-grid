"""Tests for economic value utilities."""

from __future__ import annotations

import numpy as np

from safegrid.evaluation.economic import compute_forecast_economic_value


def test_compute_forecast_economic_value_improvement():
    y = np.array([100.0, 200.0, 300.0])
    baseline = np.array([110.0, 190.0, 320.0])  # errors 10, 10, 20
    challenger = np.array([105.0, 195.0, 305.0])  # errors 5, 5, 5
    out = compute_forecast_economic_value(y, challenger, baseline, price_per_mwh=10.0)
    assert out["mae_improvement_mwh"] > 0
    assert out["mwh_error_reduction_total"] == 25.0
    assert out["usd_value_eval_period"] == 250.0
