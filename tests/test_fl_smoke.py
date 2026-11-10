"""One in-process FL round on synthetic sample (fast, no Ray)."""

from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from safegrid.data.builder import build_sample_dataset
from safegrid.federated.flower_client import LoadForecastClient
from safegrid.federated.loop import run_fl_inprocess
from safegrid.federated.partitions import build_all_clients, ensure_demand_forecast


def test_one_fl_round_inprocess():
    df = ensure_demand_forecast(build_sample_dataset(n_days=31, seed=0))
    clients = build_all_clients(
        df,
        train_end="2024-01-20",
        val_end="2024-01-27",
        max_train_rows=300,
        max_eval_rows=100,
        seed=0,
    )
    fit_config = {"local_epochs": 1, "batch_size": 64, "lr": 1e-3, "proximal_mu": 0.0}
    global_params, meta, _ = run_fl_inprocess(
        clients,
        strategy="fedavg",
        num_rounds=1,
        hidden=(16, 8),
        device="cpu",
        fit_config=fit_config,
        fraction_fit=1.0,
        seed=0,
    )
    assert len(global_params) > 0
    assert meta["rounds"][0]["clients_sampled"] == 2
    assert meta["rounds"][0]["parameter_bytes"] > 0

    ba = next(iter(clients.keys()))
    client = LoadForecastClient(clients[ba], hidden=(16, 8), device="cpu")
    loss, n, metrics = client.evaluate(global_params, {})
    assert n > 0
    assert "mae" in metrics


def test_run_fl_experiment_smoke_config(tmp_path, monkeypatch):
    from pathlib import Path

    import pandas as pd

    from safegrid.federated.runner import run_fl_experiment

    df = ensure_demand_forecast(build_sample_dataset(n_days=31, seed=0))
    monkeypatch.setattr(pd, "read_parquet", lambda _path: df.copy())

    cfg = OmegaConf.load("configs/experiments/eia930_fl_mlp_smoke.yaml")
    cfg.data.output_path = "data/processed/sample_1mo.parquet"
    cfg.output_dir = str(tmp_path / "out")
    root = Path(__file__).resolve().parents[1]
    payload = run_fl_experiment(cfg, root=root)
    assert "federated" in payload["results"]
    assert "local" in payload["results"]
    assert payload["results"]["federated"]["test"]["pooled"]["mae"] > 0


def test_ditto_carries_each_clients_personalized_weights(monkeypatch):
    from safegrid.federated import flower_client, loop

    updates = []

    class ToyModel:
        def __init__(self, *args, **kwargs):
            self.weight = 0.0

        def get_parameters(self):
            return [np.array([self.weight])]

        def set_parameters(self, parameters):
            self.weight = parameters[0].item()

        def fit_arrays(self, x, y, base, *, global_params, config, scaler):
            personalized = config.local_epochs == 2
            if personalized:
                updates.append((self.weight, global_params[0].item()))
            else:
                assert config.proximal_mu == 0.0
            self.weight += y.item() if personalized else 1
            return 0.0

    monkeypatch.setattr(loop, "FedResidualMLP", ToyModel)
    monkeypatch.setattr(flower_client, "FedResidualMLP", ToyModel)
    clients = {
        ba: SimpleNamespace(
            ba_id=ba,
            feature_cols=["x"],
            x_train=np.zeros((1, 1)),
            y_train=np.array([increment]),
            base_train=np.zeros(1),
            n_train=1,
            scaler=None,
        )
        for ba, increment in (("A", 10), ("B", 20))
    }

    global_params, _, local = run_fl_inprocess(
        clients,
        strategy="ditto",
        num_rounds=2,
        hidden=(1,),
        device="cpu",
        fit_config={"local_epochs": 1, "ditto_local_epochs": 2, "proximal_mu": 0.5},
    )

    assert updates == [(1, 0), (1, 0), (11, 1), (21, 1)]
    assert local["A"][0].item() == 21
    assert local["B"][0].item() == 41
    assert global_params[0].item() == 2


def test_ditto_uploads_global_copy_and_large_lambda_anchors_personal_model():
    from safegrid.models.fed_residual_mlp import parameter_bytes

    arrays = SimpleNamespace(
        ba_id="A",
        feature_cols=["x"],
        x_train=np.zeros((16, 1)),
        y_train=np.ones(16),
        base_train=np.zeros(16),
        n_train=16,
        scaler=None,
    )
    broadcast = [np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)]
    previous = [broadcast[0].copy(), np.array([0.2], dtype=np.float32)]
    client = LoadForecastClient(arrays, hidden=(), mode="ditto", local_params=previous)

    upload, _, metrics = client.fit(
        broadcast,
        {"batch_size": 16, "lr": 0.02, "ditto_lambda": 1e6, "ditto_local_epochs": 100},
    )

    assert metrics["bytes_up"] == parameter_bytes(upload)
    for returned, requested in zip(upload, client.get_parameters({}), strict=True):
        np.testing.assert_array_equal(returned, requested)
    np.testing.assert_allclose(upload[1], [0.02], atol=1e-6)
    assert not np.allclose(client._local_params[1], upload[1])
    for personalized, anchor in zip(client._local_params, broadcast, strict=True):
        np.testing.assert_allclose(personalized, anchor, atol=0.002)
