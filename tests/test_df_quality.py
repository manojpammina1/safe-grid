import pandas as pd

from safegrid.evaluation.df_quality import forecast_quality_flags


def test_forecast_flags_use_training_reference_and_flag_missing_or_large_errors():
    frame = pd.DataFrame(
        {
            "ba_id": ["A"] * 5,
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"),
            "split": ["train", "train", "val", "val", "val"],
            "demand": [100.0] * 5,
            "demand_forecast": [99.0, 99.0, 98.0, 94.0, 0.0],
        }
    )
    flags = forecast_quality_flags(frame, {"A": "UTC"})
    assert flags.training_median_daily_mae.tolist() == [1.0] * 5
    assert flags.flagged.tolist() == [False, False, False, True, True]
