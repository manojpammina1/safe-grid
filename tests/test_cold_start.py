from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from safegrid.config.forecast_task import load_feature_tier
from safegrid.evaluation.cluster_stats import ba_bootstrap, holm
from safegrid.federated.cold_start import cold_start_split, ditto_join, fine_tune
from safegrid.federated.flower_client import LoadForecastClient
from scripts.run_cold_start import parser, run


def test_target_history_calendar_publication_lag_and_donor_exclusion():
    tier = load_feature_tier("dfout_wnone")
    times = pd.date_range("2023-12-01", "2024-05-28", freq="h", tz="UTC")
    rows = []
    for ba in ("NYIS", "MISO"):
        frame = pd.DataFrame({column: 0.0 for column in tier.allowed_columns}, index=times)
        frame["timestamp"] = times
        frame["forecast_origin_utc"] = times.floor("D")
        frame["ba_id"] = ba
        frame["demand"] = np.arange(len(times)) + 100.0
        rows.append(frame.reset_index(drop=True))
    data = pd.concat(rows, ignore_index=True)
    split = cold_start_split(data, "NYIS", 30, "2024-04-01", tier)
    assert set(split.donors.ba_id) == {"MISO"}
    assert split.expected_history_hours == 719  # spring transition loses an hour
    assert split.available_history_hours == 718  # final hour is not yet published
    assert split.missing_history_hours == 0
    assert split.train.timestamp.min() >= pd.Timestamp("2024-03-02T05:00Z") + pd.Timedelta(days=7)
    assert split.train.timestamp.max() <= split.onboarding_utc - pd.Timedelta(hours=2)
    assert split.donors.timestamp.max() <= split.onboarding_utc - pd.Timedelta(hours=2)
    assert split.evaluation.timestamp.min() == split.onboarding_utc
    assert len(split.evaluation) == 56 * 24
    missing = data.drop(
        data[(data.ba_id == "NYIS") & (data.timestamp == "2024-03-12T06:00Z")].index
    )
    assert cold_start_split(missing, "NYIS", 30, "2024-04-01", tier).missing_history_hours == 1
    # Exclusion from a common-feature cohort does not erase an otherwise legal
    # historical observation or make it unavailable for timestamp lags.
    complete_history = cold_start_split(
        missing, "NYIS", 30, "2024-04-01", tier, history_observations=data
    )
    assert complete_history.missing_history_hours == 0
    assert complete_history.available_history_hours == 718


def toy_client(ba, value):
    return SimpleNamespace(
        ba_id=ba,
        feature_cols=["x"],
        x_train=np.zeros((16, 1), dtype=np.float32),
        y_train=np.full(16, value, dtype=np.float32),
        base_train=np.zeros(16, dtype=np.float32),
        n_train=16,
        scaler=None,
    )


def test_large_proximal_strength_keeps_fine_tune_near_frozen_federation():
    initial = [np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)]
    client = toy_client("target", 1.0)
    ordinary = fine_tune(initial, client, hidden=(), epochs=100, lr=0.02, batch_size=16)
    anchored = fine_tune(
        initial, client, hidden=(), epochs=100, lr=0.02, batch_size=16, proximal_mu=1e6
    )
    assert ordinary.get_parameters()[1][0] > 0.5
    for actual, expected in zip(anchored.get_parameters(), initial, strict=True):
        np.testing.assert_allclose(actual, expected, atol=0.002)
    np.testing.assert_array_equal(initial[1], [0.0])


def test_ditto_join_trains_donors_and_keeps_personal_weights_distinct(monkeypatch):
    import torch

    torch.set_num_threads(1)
    client = toy_client("target", 5.0)
    donor = toy_client("donor", -2.0)
    initial = [np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)]
    calls = []
    original = LoadForecastClient.fit

    def track(self, parameters, config):
        result = original(self, parameters, config)
        calls.append((self.ba_id, [p.copy() for p in result[0]]))
        return result

    monkeypatch.setattr(LoadForecastClient, "fit", track)
    personal, meta = ditto_join(
        initial,
        {"donor": donor},
        client,
        hidden=(),
        rounds=5,
        epochs=1,
        personal_epochs=1,
        lr=0.02,
        strength=0.1,
        batch_size=16,
        seed=0,
    )
    assert [ba for ba, _ in calls].count("donor") == 5
    assert [ba for ba, _ in calls].count("target") == 5
    target_upload = [weights for ba, weights in calls if ba == "target"][-1]
    assert not np.allclose(personal.get_parameters()[1], target_upload[1])
    assert meta
    with pytest.raises(ValueError, match="absent"):
        ditto_join(
            initial,
            {"target": client},
            client,
            hidden=(),
            rounds=1,
            epochs=1,
            personal_epochs=1,
            lr=0.01,
            strength=0.1,
            batch_size=16,
            seed=0,
        )


def test_cold_start_guard_runs_before_loading_any_dataset():
    with pytest.raises(PermissionError, match="H1 is sealed"):
        run(parser().parse_args(["--split", "h1"]))


def test_cluster_bootstrap_and_holm_match_known_toy_values():
    result = ba_bootstrap([2, 2, 2])
    assert (result["median"], result["ci_lower"], result["ci_upper"]) == (2, 2, 2)
    assert ba_bootstrap([1, 2, 4]) == ba_bootstrap([1, 2, 4])
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.9]), [0.04, 0.09, 0.09, 0.9])
    with pytest.raises(ValueError, match="finite"):
        ba_bootstrap([np.nan])
    with pytest.raises(ValueError, match="p values"):
        holm([1.1])


def test_selection_matches_transfer_budgets_before_selecting_proximal_lambda(tmp_path):
    import json

    from scripts.analyze_cold_start import select

    rows = []
    first = {"epochs": 1, "lr": 0.001}
    second = {"epochs": 3, "lr": 0.01}
    variants = {
        "local_lgbm": [({"leaves": 31, "min_child": 20}, 0.3)],
        "local_mlp": [({"epochs": 1}, 0.3)],
        "pool_ft": [(first, 0.1), (second, 0.2)],
        "fed_ft": [(first, 0.5), (second, 0.2)],
        "fed_prox_ft": [
            ({**first, "strength": 0.01}, 0.01),
            ({**second, "strength": 0.1}, 0.1),
            ({**second, "strength": 1.0}, 0.2),
        ],
    }
    for arm, candidates in variants.items():
        for settings, error in candidates:
            for ba in range(20):
                for date in range(4):
                    for history in (30, 90, 365):
                        rows.append(
                            {
                                "arm": arm,
                                "variant": json.dumps(settings, sort_keys=True),
                                "settings": settings,
                                "nmae": error,
                                "ba_id": str(ba),
                                "onboarding": date,
                                "k": history,
                            }
                        )
    folder = tmp_path / "BA/2024-04-01/seed0"
    folder.mkdir(parents=True)
    (folder / "sweep.json").write_text(json.dumps({"metrics": rows}))
    select(tmp_path)
    selected = json.loads((tmp_path / "selected_settings.json").read_text())["settings"]
    assert selected["pool_ft"] == selected["fed_ft"] == second
    assert selected["fed_prox_ft"] == {**second, "strength": 0.1}
