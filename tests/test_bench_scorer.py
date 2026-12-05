import json

import numpy as np
import pandas as pd
import pytest
import yaml

from benchmark.scorer.safegrid_bench.scorer import Benchmark, validate_predictions


def toy_release(tmp_path):
    timestamps = pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T01:00Z"])
    truth = pd.DataFrame(
        {
            "ba_id": ["A", "A"],
            "target_utc": timestamps,
            "origin_utc": [timestamps[0]] * 2,
            "demand_mw": [10.0, 20.0],
        }
    )
    index = truth.drop(columns="demand_mw").assign(quality_flag=False)
    truth.to_parquet(tmp_path / "data.parquet", index=False)
    index.to_parquet(tmp_path / "index.parquet", index=False)
    (tmp_path / "norm.json").write_text(
        json.dumps(
            {
                "common": {
                    "A": {
                        "mean_training_load": 10.0,
                        "seasonal_training_mae": 4.0,
                        "timezone": "UTC",
                    }
                }
            }
        )
    )
    pd.DataFrame({"ba_id": ["A"], "nmae": [0.7], "nmae_screened": [0.7]}).to_csv(
        tmp_path / "reference.csv", index=False
    )
    (tmp_path / "protocol.yaml").write_text(
        yaml.safe_dump(
            {
                "normalization": "norm.json",
                "splits": {
                    "toy": {
                        "data": "data.parquet",
                        "indexes": {"common": "index.parquet"},
                        "local_reference": {"common": "reference.csv"},
                    }
                },
            }
        )
    )
    return Benchmark(tmp_path), truth, index


def test_standalone_scorer_known_metrics_and_untrusted_supplied_labels(tmp_path):
    benchmark, truth, _ = toy_release(tmp_path)
    predictions = truth.drop(columns="demand_mw").assign(yhat=[18.0, 12.0], y=999.0)
    _, per_ba, summary = benchmark.full_history(predictions, "toy")
    assert per_ba.mae.iloc[0] == 8.0
    assert per_ba.nmae.iloc[0] == 0.8
    assert per_ba.mase.iloc[0] == 2.0
    assert per_ba.daily_peak_mae.iloc[0] == 2.0
    assert per_ba.peak_timing_error_h.iloc[0] == 1.0
    assert summary["harm_share_vs_local_lgbm"] == 1.0


def test_rescored_baseline_does_not_harm_itself_through_csv_roundoff(tmp_path):
    benchmark, truth, _ = toy_release(tmp_path)
    pd.DataFrame({"ba_id": ["A"], "nmae": [np.nextafter(0.1, 0)]}).to_csv(
        tmp_path / "reference.csv", index=False
    )
    predictions = truth.drop(columns="demand_mw").assign(yhat=[11.0, 21.0])
    _, _, summary = benchmark.full_history(predictions, "toy")
    assert summary["harm_share_vs_local_lgbm"] == 0
    from benchmark.scorer.safegrid_bench.scorer import error_harm_share

    assert error_harm_share(pd.Series([1 + 2e-11, 1 + 5e-13]), 1) == 0.5


def test_standalone_scorer_averages_seed_metrics_without_ensembling(tmp_path):
    benchmark, truth, _ = toy_release(tmp_path)
    a = truth.drop(columns="demand_mw").assign(yhat=[0.0, 30.0], seed=0)
    b = truth.drop(columns="demand_mw").assign(yhat=[20.0, 10.0], seed=1)
    _, _, summary = benchmark.full_history(pd.concat([a, b], ignore_index=True), "toy")
    assert summary["median_nmae"] == 1.0
    assert summary["seeds"] == 2


def test_standalone_validation_rejects_missing_duplicate_nonfinite_and_naive_time(tmp_path):
    _, truth, index = toy_release(tmp_path)
    predictions = truth.drop(columns="demand_mw").assign(yhat=[10.0, 20.0])
    with pytest.raises(ValueError, match="missing"):
        validate_predictions(predictions.iloc[:1], index)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_predictions(pd.concat([predictions, predictions]), index)
    with pytest.raises(ValueError, match="nonfinite"):
        validate_predictions(predictions.assign(yhat=np.nan), index)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_predictions(
            predictions.assign(target_utc=predictions.target_utc.dt.tz_localize(None)), index
        )


def test_cold_start_scoring_forms_paired_ratios_before_averaging_onboarding_dates(tmp_path):
    benchmark, truth, _ = toy_release(tmp_path)
    april = truth.copy()
    april["target_utc"] = april.target_utc + pd.Timedelta(days=90)
    april["origin_utc"] = april.origin_utc + pd.Timedelta(days=90)
    april["demand_mw"] = [100.0, 200.0]
    truth = pd.concat([truth, april], ignore_index=True)
    truth.to_parquet(tmp_path / "data.parquet", index=False)
    truth.drop(columns="demand_mw").assign(quality_flag=False).to_parquet(
        tmp_path / "index.parquet", index=False
    )
    dates = ["2025-01-01", "2025-04-01"]
    benchmark.protocol["timezones"] = {"A": "UTC"}
    benchmark.protocol["cold_start"] = {
        "history_days": [30, 90],
        "window_days": 56,
        "onboarding": {"toy": dates},
    }
    benchmark.protocol["splits"]["toy"].update(
        cold_normalization="cold_norm.parquet", cold_local_reference="cold_reference.csv"
    )
    norms = []
    reference = []
    for k in [30, 90]:
        for date, mean, scale, error in zip(
            dates, [10.0, 100.0], [4.0, 40.0], [1.0, 10.0], strict=True
        ):
            norms.append(
                {
                    "ba_id": "A",
                    "k": k,
                    "onboarding": date,
                    "mean_history_load": mean,
                    "seasonal_history_mae": scale,
                }
            )
            reference.append({"ba_id": "A", "k": k, "onboarding": date, "nmae": error})
    pd.DataFrame(norms).to_parquet(tmp_path / "cold_norm.parquet", index=False)
    pd.DataFrame(reference).to_csv(tmp_path / "cold_reference.csv", index=False)
    part = truth.drop(columns="demand_mw").assign(yhat=[30.0, 40.0, 600.0, 700.0])
    part["onboarding"] = part.target_utc.dt.strftime("%Y-%m-%d")
    predictions = pd.concat([part.assign(k=k) for k in [30, 90]], ignore_index=True)
    _, per_ba, summary = benchmark.cold_start(predictions, "toy")
    np.testing.assert_array_equal(per_ba.nmae, [3.5, 3.5])
    np.testing.assert_array_equal(per_ba.error_ratio_vs_local_lgbm, [1.25, 1.25])
    assert all(r["harm_share_gt2pct_vs_local_lgbm"] == 1.0 for r in summary["histories"])
    with pytest.raises(ValueError, match="missing"):
        benchmark.cold_start(predictions.iloc[:2], "toy")
