from argparse import Namespace

import pandas as pd
import pytest

from scripts.verify_holdout import main, verify_prediction_frame


def test_overall_completion_guard_precedes_holdout_reads(tmp_path):
    with pytest.raises(PermissionError, match="sealed"):
        main(
            Namespace(
                root=tmp_path,
                split="H1",
                prereg=tmp_path / "none",
                freeze=tmp_path / "none",
                h1_receipt=None,
            )
        )


def test_prediction_verification_detects_coverage_truth_origin_and_metric_changes():
    expected = pd.DataFrame(
        {
            "ba_id": ["A", "A"],
            "timestamp": pd.to_datetime(["2025-01-01T01:00Z", "2025-01-01T02:00Z"]),
            "forecast_origin_utc": pd.to_datetime(["2025-01-01T00:00Z"] * 2),
            "demand": [11.0, 13.0],
            "demand_lag_168": [10.0, 12.0],
            "demand_forecast": [9.0, 9.0],
        }
    )
    prediction = expected.rename(
        columns={
            "timestamp": "target_utc",
            "forecast_origin_utc": "origin_utc",
            "demand": "y",
            "demand_lag_168": "seasonal_naive",
            "demand_forecast": "eia_df",
        }
    ).assign(yhat=[10.0, 12.0])
    stored = {"A": {"mae": 1.0, "nmae": 0.1}}
    verify_prediction_frame(prediction, expected, {"A": 10.0}, stored)
    with pytest.raises(AssertionError):
        verify_prediction_frame(prediction.iloc[:1], expected, {"A": 10.0}, stored)
    with pytest.raises(AssertionError):
        verify_prediction_frame(prediction.assign(y=999.0), expected, {"A": 10.0}, stored)
    with pytest.raises(ValueError, match="Duplicate"):
        verify_prediction_frame(pd.concat([prediction, prediction]), expected, {"A": 10.0}, stored)
    with pytest.raises(ValueError, match="Stored metric"):
        verify_prediction_frame(prediction, expected, {"A": 100.0}, stored)
