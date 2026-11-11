import numpy as np
import pandas as pd
import pytest

from safegrid.config.forecast_task import load_feature_tier
from safegrid.data.builder import build_sample_dataset
from safegrid.evaluation.leakage import per_ba_metrics
from safegrid.features.lags import add_lag_features
from safegrid.federated.partitions import build_client_arrays
from scripts.run_leakage_audit import CELLS, parser, run


@pytest.mark.parametrize("name", CELLS)
def test_tier_inputs_are_an_exact_allow_list(name):
    tier = load_feature_tier(name)
    available = [*tier.allowed_columns, "demand", "ba_id", "unapproved_feature"]
    assert tier.resolve(available) == list(tier.allowed_columns)
    assert "demand" not in tier.resolve(available)
    assert ("demand_forecast" in tier.allowed_columns) == (
        name.startswith("dfin_") or name == "legacy_rowshift"
    )
    assert ("temp_f" in tier.allowed_columns) == (tier.weather == "observed")
    assert ("temp_fcst_f" in tier.allowed_columns) == (tier.weather == "forecast")
    with pytest.raises(ValueError, match="requires columns"):
        tier.resolve(tier.allowed_columns[1:])


def test_residual_base_is_selected_by_the_tier():
    df = build_sample_dataset(n_days=14)
    df["demand_forecast"] = 999.0
    df["is_holiday"] = 0.0
    for name, column in (("dfin_wnone", "demand_forecast"), ("dfout_wnone", "demand_lag_168")):
        tier = load_feature_tier(name)
        client = build_client_arrays(
            df, "BA_A", tier=tier, include_test=False,
            train_end="2024-01-10", val_end="2024-01-14",
        )
        expected = df[(df["ba_id"] == "BA_A") & (df["timestamp"] <= "2024-01-10")]
        np.testing.assert_array_equal(client.base_train, expected[column].to_numpy(np.float32))


def test_timestamp_and_row_lags_agree_until_a_gap():
    times = pd.date_range("2024-11-03T00:00", periods=8, freq="h", tz="America/New_York")
    frame = pd.DataFrame({"timestamp": times, "ba_id": "A", "demand": range(8)})
    timestamp = add_lag_features(frame, lags=[1], group_col="ba_id")
    row = add_lag_features(frame, lags=[1], group_col="ba_id", lag_mode="rowshift")
    pd.testing.assert_series_equal(timestamp["demand_lag_1"], row["demand_lag_1"])
    gap = frame.drop(index=2)
    timestamp = add_lag_features(gap, lags=[1], group_col="ba_id")
    row = add_lag_features(gap, lags=[1], group_col="ba_id", lag_mode="rowshift")
    assert pd.isna(timestamp.loc[3, "demand_lag_1"])
    assert row.loc[3, "demand_lag_1"] == 1


def test_leakage_runner_checks_holdout_guard_before_loading_data():
    with pytest.raises(PermissionError, match="H1 is sealed"):
        run(parser().parse_args(["--split", "h1"]))


def test_factorial_metrics_normalize_by_training_load():
    predictions = pd.DataFrame({
        "ba_id": ["A", "A"],
        "target_utc": pd.to_datetime(["2024-01-01T10:00Z", "2024-01-01T11:00Z"]),
        "y": [10.0, 20.0], "yhat": [11.0, 19.0], "seasonal_naive": [8.0, 18.0],
    })
    result = per_ba_metrics(predictions, {"A": 5.0}, {"A": "UTC"})["A"]
    assert result["nmae"] == pytest.approx(0.2)
    assert result["mase"] == pytest.approx(0.5)
    assert result["daily_peak_mae"] == pytest.approx(1.0)
