"""One in-process FL round on synthetic sample (fast, no Ray)."""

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
