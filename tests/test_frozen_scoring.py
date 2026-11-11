import argparse
import json

import pandas as pd
import pytest

from scripts.score_frozen_full_history import main, score_job


def test_full_history_scoring_guard_precedes_model_or_data_access(tmp_path):
    args = argparse.Namespace(
        split="H1",
        prereg=tmp_path / "missing.yaml",
        freeze=tmp_path / "missing.json",
        h1_receipt=None,
    )
    with pytest.raises(PermissionError, match="sealed"):
        main(args)


def test_scoring_uses_training_denominator_and_cached_prediction_integrity(tmp_path):
    base = tmp_path / "output"
    cohort = base / "cohort"
    cohort.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "ba_id": ["NYIS"] * 4,
            "timestamp": pd.to_datetime(
                ["2023-01-01T10:00Z", "2023-01-01T11:00Z", "2025-01-01T10:00Z", "2025-01-01T11:00Z"]
            ),
            "forecast_origin_utc": pd.to_datetime(
                ["2023-01-01T05:00Z"] * 2 + ["2025-01-01T05:00Z"] * 2
            ),
            "split": ["train", "train", "H1", "H1"],
            "demand": [10.0, 20.0, 12.0, 14.0],
            "demand_lag_168": [8.0, 18.0, 11.0, 13.0],
            "demand_forecast": [10.0, 20.0, 12.0, 14.0],
        }
    )
    for cell in ["dfout_wfcst", "dfin_wobs"]:
        frame.to_parquet(cohort / f"{cell}.parquet", index=False)
    job = ("dfout_wfcst", "seasonal_naive", 0, False, "H1", str(base), "unused", "toy-prereg")
    score_job(job)
    out = base / "main/dfout_wfcst/seasonal_naive/seed0"
    metrics = json.loads((out / "metrics_per_ba.json").read_text())
    assert metrics["split"] == "H1"
    assert metrics["per_ba"]["NYIS"]["nmae"] == pytest.approx(1 / 15)
    assert metrics["per_ba"]["NYIS"]["mase"] == pytest.approx(0.5)
    assert score_job(job)["cached"] is True
    (out / "predictions.parquet").write_bytes(b"tampered")
    with pytest.raises(AssertionError):
        score_job(job)
