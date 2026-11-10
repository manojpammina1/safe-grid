import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from safegrid.data.builder import build_sample_dataset
from safegrid.data.eia930_v5 import calendar_features, utc_calendar
from safegrid.data.holdout import read_scoring_split, require_holdout_authorization
from safegrid.federated.partitions import build_all_clients
from safegrid.federated.validation import NeuralBudget, fit_validation_neural_arm, validation_nmae


def test_utc_calendar_lags_at_dst_and_a_missing_hour():
    tz = "America/New_York"
    calendar = utc_calendar("2024-03-08", "2024-03-12", tz)
    assert len(calendar) == 119
    missing = pd.Timestamp("2024-03-09T10:00Z")
    raw = pd.DataFrame({
        "timestamp_utc": calendar,
        "demand": np.arange(len(calendar)) + 100.0,
        "demand_forecast": np.nan,
    })
    raw = raw[raw["timestamp_utc"] != missing]
    frame = calendar_features(raw, calendar, tz, publication_lag_hours=1)
    assert frame.loc[missing, "calendar_gap"]
    assert pd.isna(frame.loc[missing + pd.Timedelta(hours=24), "demand_lag_24"])
    source = missing + pd.Timedelta(hours=1)
    target = source + pd.Timedelta(hours=24)
    assert frame.loc[target, "demand_lag_24"] == frame.loc[source, "demand"]
    late = pd.Timestamp("2024-03-12T03:00Z")
    assert pd.isna(frame.loc[late, "demand_lag_24"])
    assert len(utc_calendar("2024-11-03", "2024-11-03", tz)) == 25


def test_holdout_authorization_precedes_any_scoring_read(tmp_path):
    missing_data = tmp_path / "sealed.parquet"
    with pytest.raises(PermissionError, match="H1 is sealed"):
        read_scoring_split(missing_data, "H1")

    prereg = tmp_path / "prereg.yaml"
    prereg.write_text("study: paper_b\n", encoding="utf-8")
    digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"approved": True, "prereg_sha256": digest}))
    require_holdout_authorization("H1", prereg=prereg, freeze=freeze)
    with pytest.raises(PermissionError, match="until H1 is complete"):
        read_scoring_split(missing_data, "H2", prereg=prereg, freeze=freeze)
    receipt = tmp_path / "h1_receipt.json"
    receipt.write_text(json.dumps({"status": "complete", "split": "H1", "prereg_sha256": digest}))
    require_holdout_authorization("H2", prereg=prereg, freeze=freeze, h1_receipt=receipt)
    prereg.write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="does not approve"):
        read_scoring_split(missing_data, "H1", prereg=prereg, freeze=freeze)


@pytest.mark.parametrize("arm", ["local", "centralized", "fedavg", "ditto"])
def test_validation_neural_budgets_have_no_test_rows(arm):
    df = build_sample_dataset(n_days=14, seed=0)
    clients = build_all_clients(
        df, train_end="2024-01-10", val_end="2024-01-14",
        max_train_rows=60, max_eval_rows=20, include_test=False,
    )
    assert all(len(client.y_test) == 0 for client in clients.values())
    budget = NeuralBudget(
        max_rounds=2, epochs_per_round=2, batch_size=32, lr=0.01, patience=1,
        ditto_lambda=0.1, ditto_personal_epochs=1, hidden=(4,),
    )
    models, stats = fit_validation_neural_arm(arm, clients, budget, seed=0)
    assert stats["epoch_cap_per_ba"] == 4
    assert 0 < stats["gradient_steps"] <= 16
    assert all(np.isfinite(list(validation_nmae(models, clients).values())))
    if arm == "ditto":
        assert stats["global_epochs_per_round"] + stats["personal_epochs_per_round"] == 2
