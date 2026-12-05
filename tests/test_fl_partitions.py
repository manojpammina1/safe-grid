import pandas as pd

from safegrid.data.builder import build_sample_dataset, chronological_splits
from safegrid.federated.features import default_forecast_safe_features
from safegrid.federated.partitions import build_all_clients, ensure_demand_forecast, list_bas


def test_ensure_demand_forecast_proxy():
    df = build_sample_dataset(n_days=14, seed=0)
    out = ensure_demand_forecast(df)
    assert "demand_forecast" in out.columns
    assert out["demand_forecast"].notna().all()


def test_build_all_clients_two_bas():
    df = build_sample_dataset(n_days=31, seed=0)
    df = ensure_demand_forecast(df)
    train, val, test = chronological_splits(
        df, train_end="2024-01-20", val_end="2024-01-27"
    )
    full = pd.concat([train, val, test])
    clients = build_all_clients(
        full,
        train_end="2024-01-20",
        val_end="2024-01-27",
        max_train_rows=200,
    )
    assert len(clients) == 2
    ba = next(iter(clients.values()))
    assert len(ba.feature_cols) == len(default_forecast_safe_features(df.columns))
    assert ba.x_train.shape[1] == len(ba.feature_cols)
    assert ba.x_test.shape[0] > 0
    assert ba.scaler.feat_mean.shape[0] == len(ba.feature_cols)


def test_list_bas_subset():
    df = build_sample_dataset(n_days=14, seed=0)
    bas = list_bas(df, ["BA_A"])
    assert bas == ["BA_A"]
